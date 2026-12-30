import math

import pytest
import torch
from torch import nn

from codon.block import Stack
from codon.block.norm import L1RMSNorm, LayerNorm, RMSNorm, ZCLayerNorm, ZCRMSNorm


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_infinite_gradient_is_not_healthy(device):
    model = Stack.from_factory(lambda _: nn.Linear(16, 16), 4).to(device)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    assert not model.issue.has_issues
    model[1].weight.grad[0, 0] = float("inf")
    assert model.issue.has_issues
    assert model.issue.inf_grads == ["layers.1.weight"]
    model[1].weight.grad[-1, -1] = float("nan")
    assert model.issue.nan_grads == model.issue.inf_grads
    model[1].weight.grad.zero_()
    model[0].bias.grad = None
    assert model.unused_params == ["layers.0.bias"]
    model[0].bias.requires_grad_(False)
    assert not model.issue.has_issues


def test_replacing_same_version_parameters_and_eval():
    model = Stack([nn.Linear(4, 4)]).eval()
    model[0].weight = nn.Parameter(torch.zeros(4, 4))
    assert not model.issue.has_issues
    model[0].weight = nn.Parameter(torch.full((4, 4), float("nan")))
    assert model.issue.nan_params == ["layers.0.weight"]
    model.replace_layer(0, nn.Dropout(1))
    x = torch.ones(3, 4)
    torch.testing.assert_close(model(x).output, x)


def test_sparse_embedding_repeated_indices():
    model = Stack([nn.Embedding(128, 4, sparse=True)])
    model(torch.tensor([1, 2, 1])).output.sum().backward()
    assert not model.issue.has_issues
    assert model.grad_norm == pytest.approx(math.sqrt(20))
    assert model.check_gradients()["layers.0.weight"]["norm"] == pytest.approx(math.sqrt(20))
    assert model[0].weight.grad.is_sparse


def test_mixed_dtype_norms():
    model = Stack([nn.Linear(4, 4, bias=False).double(), nn.Linear(4, 4, bias=False).half()])
    for p in model.parameters():
        p.grad = torch.full_like(p, 32768.0)
    assert math.isfinite(model.grad_norm)
    assert model.grad_norm == pytest.approx(32768 * math.sqrt(32))
    assert all(v["status"] == "ok" for v in model.check_gradients().values())


@pytest.mark.parametrize("cls", [ZCRMSNorm, L1RMSNorm])
def test_vector_norm_backward(cls):
    mod = cls(4)
    x = torch.tensor([-1.0, 0.25, 0.75, 3.0], requires_grad=True)
    mod(x).sum().backward()
    denom = (x.square().mean() + mod.eps).sqrt() if cls is ZCRMSNorm else x.abs().mean() + mod.eps
    torch.testing.assert_close(mod.gamma.grad, x / denom)


@pytest.mark.parametrize("cls", [ZCRMSNorm, L1RMSNorm, RMSNorm, LayerNorm, ZCLayerNorm])
def test_channel_first_fp64_gradcheck(cls):
    mod = cls(4, channel_first=True).double()
    x = (torch.rand(2, 4, 3, dtype=torch.double) + 0.3).requires_grad_()
    assert torch.autograd.gradcheck(mod, (x,), fast_mode=True)


def test_inference_mode_construction_and_parameter_update():
    with torch.inference_mode():
        model = Stack([LayerNorm(4)])
        x = torch.randn(2, 4, dtype=torch.bfloat16)
        before = model(x).output
        assert not model.issue.has_issues
        model[0].weight.zero_()
        assert not model(x).output.any()
        assert before.any()
        model[0].weight.fill_(float("inf"))
        assert model.issue.inf_params == ["layers.0.weight"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("cls", [LayerNorm, ZCLayerNorm])
def test_cuda_channel_first_moments(cls):
    model = cls(37, channel_first=True).cuda()
    x = torch.randn(2, 37, 113, device="cuda", requires_grad=True)
    g = torch.randn_like(x)
    out = model(x)
    scale = model.weight + 1 if cls is ZCLayerNorm else model.weight
    ref = torch.nn.functional.layer_norm(
        x.transpose(1, 2), (37,), scale, model.bias, model.eps
    ).transpose(1, 2)
    inputs = (x, model.weight, model.bias)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        torch.autograd.grad(out, inputs, g), torch.autograd.grad(ref, inputs, g),
        atol=5e-5, rtol=2e-5,
    )
