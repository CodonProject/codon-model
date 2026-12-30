import pytest
import torch
from torch import nn

from codon import CoreModel
from codon.block import Stack, RMSNorm, MultiHeadAttention
from codon.ops.attn_cuda.linalg import _solve_unit_lower_doubling


def test_stack_factory():
    model = Stack.from_factory(
        lambda i: nn.Linear(8, 8), 3, share_weights=True, checkpoint_layers=[1]
    )
    assert model[0] is model[2]
    assert model.count_params() == 72
    model.initialize("orthogonal")
    x = torch.randn(3, 8)
    output = model(x, output_hidden_states=True)
    assert len(output.hidden_states) == 4
    output.output.sum().backward()
    assert model[0].weight.grad is not None
    model.replace_layer(1, nn.ReLU())
    assert model.describe()[1]["layer"] == "ReLU"
    assert model[0] is model[2]
    with pytest.raises(IndexError):
        model.checkpoint_layers([3])
    with pytest.raises(ValueError):
        Stack.from_factory(nn.ReLU, 0)


def test_tied_weights():
    model = Stack([nn.Embedding(6, 4, padding_idx=0), nn.Linear(4, 6)])
    model[1].weight = model[0].weight
    torch.manual_seed(42)
    model.initialize("transformer", residual_scale=0.5, residual_names=["layers.1"])
    torch.manual_seed(42)
    expected = torch.empty(6, 4).normal_(std=0.02) * 0.5
    expected[0].zero_()
    torch.testing.assert_close(model[0].weight, expected)


def test_inspection():
    model = Stack.from_factory(lambda i: nn.Linear(4, 4), 2, share_weights=True)
    assert isinstance(model, CoreModel)
    model[0].eval()
    x = torch.randn(3, 4)
    rows = model.summary(x)
    assert sum(r["parameters"] for r in rows.values()) == 20
    assert len(rows["layers.0"]["calls"]) == 2
    assert model.training and not model[0].training
    assert model.benchmark(x, iterations=3, warmup=1)["p95_ms"] > 0
    assert model.estimate_memory(state_bytes_per_param=0)["total"] == 160
    assert all(v["status"] == "missing" for v in model.check_gradients().values())
    opt = torch.optim.AdamW(model.parameters())
    model(x).output.sum().backward()
    opt.step()
    assert model.estimate_memory(opt)["optimizer"] == 168
    model[0].weight.grad[0, 0] = float("inf")
    assert model.check_gradients()["layers.0.weight"]["status"] == "nonfinite"
    with pytest.raises(RuntimeError):
        model.summary(torch.empty(2, 5))
    assert not model[0]._forward_hooks
    with torch.device("meta"):
        model = Stack([nn.Linear(4, 8)])
        assert model.check_shapes(torch.empty(2, 4))["output"] == (2, 8)


def test_attention_backends():
    x = torch.randn(2, 5, 32)
    a = MultiHeadAttention(32, 4, backend="sdpa").eval()
    b = MultiHeadAttention(32, 4, backend="torch").eval()
    b.load_state_dict(a.state_dict())
    torch.testing.assert_close(a(x).output, b(x).output)
    assert b(x).attention_weights is None
    assert b(x, output_attentions=True).attention_weights is not None
    assert "sdpa" in a.explain_backend(x)
    with pytest.raises(ValueError):
        a(x, output_attentions=True)
    with pytest.raises(RuntimeError):
        RMSNorm(32, backend="triton")(x)


@pytest.mark.parametrize("n", [1, 3, 8])
def test_triangular_fallback(n):
    a = torch.eye(n) + torch.randn(2, n, n).tril(-1) * 0.1
    b = torch.randn(2, n, 4, requires_grad=True)
    y = _solve_unit_lower_doubling(a, b)
    torch.testing.assert_close(a @ y, b)
    y.sum().backward()
    assert torch.isfinite(b.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_rmsnorm(dtype):
    pytest.importorskip("triton")
    x = torch.randn(4, 17, 80, device="cuda", dtype=dtype, requires_grad=True)
    norm = RMSNorm(80, backend="triton").cuda()
    norm.gamma.data.uniform_(0.5, 1.5)
    y = norm(x)
    ref = torch.nn.functional.rms_norm(x, (80,), norm.gamma.to(dtype), eps=norm.eps)
    dy = torch.randn_like(y)
    grads = [torch.autograd.grad(o, (x, norm.gamma), dy) for o in (y, ref)]
    for a, b in zip((y, *grads[0]), (ref, *grads[1])):
        rel = (a.float() - b.float()).norm() / b.float().norm()
        assert rel < (0.015 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.parametrize("backend", ["torch", "sdpa"])
def test_static_stack_prefill(backend):
    from codon.block import DecoderLayer

    stack = Stack(
        [DecoderLayer(model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0, idx=0)]
    ).eval()
    stack[0].attn.backend = backend
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        cache = stack.alloc_cache(static_capacity=9)
        full = stack(x).output
        prefill = stack(x[:, :4], past_key_values=cache).output
        assert cache[0].capacity == 9
        tail = stack(x[:, 4:], past_key_values=cache).output
        torch.testing.assert_close(torch.cat([prefill, tail], 1), full, rtol=1e-4, atol=1e-5)
        with pytest.raises(RuntimeError):
            stack(x, past_key_values=cache)
