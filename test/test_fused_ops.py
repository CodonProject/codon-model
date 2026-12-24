import pytest
import torch

from codon.block import DecoderLayer
from codon.block.activation import SwiGLU
from codon.block.attention.mha import MultiHeadAttention
from codon.block.embedding import RotaryEmbedding
from codon.block.transformer.base import _TransformerDecoder
from codon.ops.qk_norm_rope import (
    fused_qk_norm_rope,
    fused_qk_norm_rope_eligible,
)
from codon.ops.residual_norm import (
    fused_add_rmsnorm,
    fused_add_rmsnorm_eligible,
)
from codon.ops.swiglu import fused_swiglu, fused_swiglu_eligible

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason='fused Triton ops require CUDA'
)


def _tols(dtype):
    if dtype == torch.float32:
        return dict(out=2e-4, grad=5e-3)
    return dict(out=1e-1, grad=5e-1)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_fused_swiglu_matches_eager(dtype):
    torch.manual_seed(0)
    x = torch.randn(2, 8, 128, device='cuda', dtype=dtype)
    tols = _tols(dtype)

    x_ref = x.detach().clone().requires_grad_(True)
    out_ref = SwiGLU()(x_ref)  # may use the fused kernel itself
    # Eager reference computed explicitly (out * silu(gate)).
    a, b = x_ref.chunk(2, dim=-1)
    ref = a * b * torch.sigmoid(b)
    ref.square().mean().backward()
    grad_ref = x_ref.grad.clone()

    x2 = x.detach().clone().requires_grad_(True)
    assert fused_swiglu_eligible(x2)
    out = fused_swiglu(x2, -1)
    out.square().mean().backward()
    assert out.shape == (2, 8, 64)
    assert torch.allclose(out, ref, atol=tols['out'], rtol=1e-2)
    assert torch.allclose(x2.grad, grad_ref, atol=tols['grad'], rtol=1e-2)
    assert out_ref.shape == out.shape


def test_fused_swiglu_eligibility_rules(monkeypatch):
    x = torch.randn(2, 8, 64, device='cuda', dtype=torch.bfloat16)
    assert fused_swiglu_eligible(x)
    assert not fused_swiglu_eligible(x.cpu())
    assert not fused_swiglu_eligible(x[..., ::2])  # non-contiguous
    assert not fused_swiglu_eligible(x.to(torch.float16))
    assert not fused_swiglu_eligible(torch.randn(4, 3, device='cuda', dtype=torch.bfloat16))  # odd last dim
    assert not fused_swiglu_eligible(x, dim=1)
    monkeypatch.setenv('CODON_DISABLE_FUSED_SWIGLU', '1')
    assert not fused_swiglu_eligible(x)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_fused_add_rmsnorm_matches_eager(dtype):
    torch.manual_seed(1)
    x = torch.randn(4, 16, 96, device='cuda', dtype=dtype)
    u = torch.randn(4, 16, 96, device='cuda', dtype=dtype)
    w = torch.randn(96, device='cuda', dtype=torch.float32)
    tols = _tols(dtype)

    xr = x.detach().clone().requires_grad_(True)
    ur = u.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    r_ref = xr + ur
    y_ref = (r_ref.float() * torch.rsqrt(r_ref.float().pow(2).mean(-1, keepdim=True) + 1e-6) * wr).to(dtype)
    (y_ref.float().square().sum()).backward()

    x2 = x.detach().clone().requires_grad_(True)
    u2 = u.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    assert fused_add_rmsnorm_eligible(x2, u2, w2)
    res, out = fused_add_rmsnorm(x2, u2, w2, 1e-6)
    (out.float().square().sum()).backward()
    assert torch.allclose(res, r_ref, atol=tols['out'], rtol=1e-2)
    assert torch.allclose(out, y_ref, atol=tols['out'], rtol=1e-2)
    assert torch.allclose(x2.grad, xr.grad, atol=tols['grad'], rtol=1e-2)
    assert torch.allclose(u2.grad, ur.grad, atol=tols['grad'], rtol=1e-2)
    assert torch.allclose(w2.grad, wr.grad, atol=tols['grad'], rtol=1e-2)


def test_fused_add_rmsnorm_eligibility_rules(monkeypatch):
    x = torch.randn(2, 8, 64, device='cuda', dtype=torch.bfloat16)
    u = torch.randn_like(x)
    w = torch.ones(64, device='cuda')
    assert fused_add_rmsnorm_eligible(x, u, w)
    assert not fused_add_rmsnorm_eligible(x.cpu(), u.cpu(), w.cpu())
    assert not fused_add_rmsnorm_eligible(x.transpose(0, 1), u.transpose(0, 1), w)
    assert not fused_add_rmsnorm_eligible(x, u[:, :4], w)
    assert not fused_add_rmsnorm_eligible(x, u, torch.ones(32, device='cuda'))
    monkeypatch.setenv('CODON_DISABLE_FUSED_ADD_RMSNORM', '1')
    assert not fused_add_rmsnorm_eligible(x, u, w)


def test_fused_add_rmsnorm_mixed_precision_residual():
    torch.manual_seed(5)
    x = torch.randn(4, 16, 96, device='cuda', dtype=torch.float32)
    u = torch.randn(4, 16, 96, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(96, device='cuda', dtype=torch.float32)

    xr = x.detach().clone().requires_grad_(True)
    ur = u.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    r_ref = xr + ur
    assert r_ref.dtype == torch.float32
    y_ref = r_ref * torch.rsqrt(r_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * wr
    y_ref.square().sum().backward()

    x2 = x.detach().clone().requires_grad_(True)
    u2 = u.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    assert fused_add_rmsnorm_eligible(x2, u2, w2)
    res, out = fused_add_rmsnorm(x2, u2, w2, 1e-6)
    out.square().sum().backward()
    assert res.dtype == torch.float32 and out.dtype == torch.float32
    assert u2.grad.dtype == torch.bfloat16
    assert torch.allclose(res, r_ref, atol=2e-4, rtol=1e-2)
    assert torch.allclose(out, y_ref, atol=2e-4, rtol=1e-2)
    assert torch.allclose(x2.grad, xr.grad, atol=5e-3, rtol=1e-2)
    assert torch.allclose(u2.grad.float(), ur.grad.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(w2.grad, wr.grad, atol=5e-3, rtol=1e-2)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_fused_qk_norm_rope_matches_eager(dtype):
    torch.manual_seed(2)
    D = 96
    q = torch.randn(2, 4, 16, D, device='cuda', dtype=dtype)
    w = torch.randn(D, device='cuda', dtype=torch.float32)
    rot = RotaryEmbedding(D, max_len=128).to('cuda')
    eps = torch.finfo(torch.float32).eps
    tols = _tols(dtype)

    qr = q.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    qn = (qr.float() * torch.rsqrt(qr.float().pow(2).mean(-1, keepdim=True) + eps) * wr).to(dtype)
    ref = rot(qn, start_pos=0)
    ref.float().square().sum().backward()

    cos, sin = rot.cos_sin(q, start_pos=0)
    q2 = q.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    assert fused_qk_norm_rope_eligible(q2, w2, cos, sin)
    out = fused_qk_norm_rope(q2, w2, eps, cos, sin)
    out.float().square().sum().backward()
    assert torch.allclose(out, ref, atol=tols['out'], rtol=1e-2)
    assert torch.allclose(q2.grad, qr.grad, atol=tols['grad'], rtol=1e-2)
    assert torch.allclose(w2.grad, wr.grad, atol=tols['grad'], rtol=1e-2)


def test_mha_uses_fused_qk_norm_rope(monkeypatch):
    import codon.block.attention.mha as mha_mod

    torch.manual_seed(3)
    rot = RotaryEmbedding(24, max_len=128).to('cuda')
    m = MultiHeadAttention(96, num_heads=4, num_kv_heads=2, use_qk_norm=True).to('cuda').eval()
    x = torch.randn(2, 10, 96, device='cuda')
    kw = dict(position_emb=rot, embedding_start=0)

    calls = []
    orig = mha_mod.fused_qk_norm_rope

    def wrapped(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(mha_mod, 'fused_qk_norm_rope', wrapped)
    with torch.no_grad():
        y_fused = m(x, **kw).output
    assert len(calls) == 2  # q and k

    monkeypatch.setenv('CODON_DISABLE_FUSED_QK_NORM_ROPE', '1')
    with torch.no_grad():
        y_ref = m(x, **kw).output
    assert torch.allclose(y_fused, y_ref, atol=2e-4, rtol=1e-3)


def test_decoder_layer_fuses_residual_norm_and_swiglu(monkeypatch):
    import codon.block.activation as act_mod
    import codon.block.transformer.base as base_mod

    torch.manual_seed(4)
    rot = RotaryEmbedding(24, max_len=128).to('cuda')
    layer = DecoderLayer(
        model_dim=96, num_heads=4, num_kv_heads=2, use_qk_norm=True,
        attn_fuse_qkv=True, ffn='swiglu', ffn_kwargs={'hidden_features': 256},
        dropout=0.0, attn_dropout=False,
    ).to('cuda').eval()
    x = torch.randn(2, 10, 96, device='cuda')

    counts = {'norm': 0, 'swiglu': 0}
    orig_norm = base_mod.fused_add_rmsnorm
    orig_swi = act_mod.fused_swiglu

    def norm_wrap(*args, **kwargs):
        counts['norm'] += 1
        return orig_norm(*args, **kwargs)

    def swi_wrap(*args, **kwargs):
        counts['swiglu'] += 1
        return orig_swi(*args, **kwargs)

    monkeypatch.setattr(base_mod, 'fused_add_rmsnorm', norm_wrap)
    monkeypatch.setattr(act_mod, 'fused_swiglu', swi_wrap)
    with torch.no_grad():
        y_fused = layer(x, position_emb=rot, embedding_start=0).output
    # One fused add+rmsnorm per layer (attn add followed by fn_norm); the
    # feed-forward residual has no norm inside the layer.
    assert counts['norm'] == 1
    assert counts['swiglu'] == 1

    monkeypatch.setenv('CODON_DISABLE_FUSED_ADD_RMSNORM', '1')
    monkeypatch.setenv('CODON_DISABLE_FUSED_SWIGLU', '1')
    monkeypatch.setenv('CODON_DISABLE_FUSED_QK_NORM_ROPE', '1')
    with torch.no_grad():
        y_ref = layer(x, position_emb=rot, embedding_start=0).output
    assert torch.allclose(y_fused, y_ref, atol=2e-4, rtol=1e-3)
    assert isinstance(layer, _TransformerDecoder)


def test_chip_lm_applies_rope_and_fuses_ops_under_autocast(monkeypatch):
    import codon.block.activation as act_mod
    import codon.block.attention.mha as mha_mod
    import codon.block.transformer.base as base_mod
    from start.build_decoder import ChipLM

    torch.manual_seed(6)
    model = ChipLM(
        vocab_size=256,
        model_dim=96,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        hidden_dim=256,
        engram_layers=(0,),
        engram_ngram_orders=(2,),
        engram_num_heads=1,
        engram_head_dim=16,
        engram_table_size=16,
    ).to('cuda').train()
    counts = {'norm': 0, 'swiglu': 0, 'qk': 0}
    for mod, name, key in (
        (base_mod, 'fused_add_rmsnorm', 'norm'),
        (act_mod, 'fused_swiglu', 'swiglu'),
        (mha_mod, 'fused_qk_norm_rope', 'qk'),
    ):
        orig = getattr(mod, name)

        def wrap(*args, _orig=orig, _key=key, **kwargs):
            counts[_key] += 1
            return _orig(*args, **kwargs)

        monkeypatch.setattr(mod, name, wrap)

    ids = torch.randint(0, 256, (2, 10), device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(ids).logits
        loss = logits.float().square().mean()
    loss.backward()
    assert counts == {'norm': 1, 'swiglu': 1, 'qk': 2}
    assert model.position_emb is not None
