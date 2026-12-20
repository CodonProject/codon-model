"""Regression tests for the performance optimizations.

These cover the behavior-preserving optimizations across attention masks,
sliding-window masks, manifold Triton kernels, norm weight-cast caching,
RL loss metrics, token compression and lazy dataset access.
"""
import torch
import torch.nn.functional as F
import pytest


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def test_attention_bool_int_float_masks_match_additive():
    from codon.ops.attention import apply_attention

    torch.manual_seed(0)
    q = torch.randn(2, 4, 6, 16, device=DEVICE)
    k = torch.randn(2, 4, 8, 16, device=DEVICE)
    v = torch.randn(2, 4, 8, 16, device=DEVICE)
    bmask = torch.ones(2, 8, device=DEVICE, dtype=torch.bool)
    bmask[0, 5:] = False
    bmask[1, 0] = False
    add = torch.zeros(2, 1, 1, 8, device=DEVICE, dtype=q.dtype).masked_fill(
        ~bmask[:, None, None, :], float('-inf')
    )
    ref = apply_attention(q, k, v, attention_mask=add, is_causal=False, additive_mask=True).output
    for mask in (bmask, bmask.to(torch.int32), bmask.to(torch.int64), bmask.float()):
        out = apply_attention(q, k, v, attention_mask=mask, is_causal=False).output
        assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)


def test_attention_causal_mask_is_cached_per_dtype_device():
    from codon.ops.attention import _additive_causal_mask

    m1 = _additive_causal_mask(4, 6, torch.float32, torch.device(DEVICE))
    m2 = _additive_causal_mask(4, 6, torch.float32, torch.device(DEVICE))
    assert m1 is m2
    assert m1.shape == (1, 1, 4, 6)
    m3 = _additive_causal_mask(4, 6, torch.float16, torch.device(DEVICE))
    assert m3 is not m1 and m3.dtype == torch.float16


def test_sliding_window_mask_matches_reference():
    from codon.utils.mask import make_sliding_window_mask, _cached_window_mask

    t = torch.tensor([[1, 2, 3, 4, 5, 0]], device=DEVICE)
    L = t.size(1)
    i = torch.arange(L, device=DEVICE)[:, None]
    j = torch.arange(L, device=DEVICE)[None, :]
    d = i - j
    for w in (1, 3):
        for causal in (True, False):
            m = make_sliding_window_mask(t, window_size=w, causal=causal)
            wm = ((d >= 0) & (d <= w)) if causal else (d.abs() <= w)
            ref = (t != 0)[:, None, None, :] & wm[None, None]
            assert torch.equal(m, ref)
    hits_before = _cached_window_mask.cache_info().hits
    make_sliding_window_mask(t, window_size=3, causal=True)
    assert _cached_window_mask.cache_info().hits > hits_before


def test_token_compression_mapping_cache_and_invalidation():
    from codon.utils.tokens import TokenCompression, apply_token_compression_to_batch

    mapping = torch.tensor([3, 4, 5, 0, 1, 2])
    comp = TokenCompression(mapping=mapping, compressed_vocab_size=3)
    ids = torch.tensor([[0, 1, 2, 5]])
    out1 = apply_token_compression_to_batch({'input_ids': ids}, comp)
    assert torch.equal(out1['input_ids'], mapping[ids])
    assert len(comp._mapping_cache) == 1
    cached = next(iter(comp._mapping_cache.values()))
    out2 = apply_token_compression_to_batch({'input_ids': ids}, comp)
    assert torch.equal(out2['input_ids'], out1['input_ids'])
    assert next(iter(comp._mapping_cache.values())) is cached
    # In-place mutation must invalidate the cache through _version.
    with torch.no_grad():
        mapping.add_(1)
    out3 = apply_token_compression_to_batch({'input_ids': ids}, comp)
    assert not torch.equal(out3['input_ids'], out1['input_ids'])


def test_norm_inference_cast_cache_and_invalidation():
    from codon.block.norm import LayerNorm, RMSNorm, NativeRMSNorm

    torch.manual_seed(0)
    x = torch.randn(2, 4, 32, dtype=torch.bfloat16, device=DEVICE)
    for cls, key in ((LayerNorm, 'weight'), (RMSNorm, 'gamma'), (NativeRMSNorm, 'weight')):
        norm = cls(32).to(DEVICE).eval()
        with torch.inference_mode():
            y1 = norm(x)
            assert '_norm_cast_cache' in norm.__dict__
            entry1 = norm._norm_cast_cache[key]
            y2 = norm(x)
            assert torch.equal(y1, y2)
            assert norm._norm_cast_cache[key] is entry1
            with torch.no_grad():
                getattr(norm, key).add_(0.25)
            y3 = norm(x)
            assert not torch.equal(y3, y1)
            assert norm._norm_cast_cache[key] is not entry1


def test_grpo_and_dpo_metrics_are_finite():
    from codon.loss.rl.grpo import GRPOLoss
    from codon.loss.rl.dpo import DPOLoss

    torch.manual_seed(0)
    B, T = 3, 5
    lp = torch.randn(B, T, device=DEVICE, requires_grad=True)
    old = lp.detach()
    adv = torch.randn(B, T, device=DEVICE)
    mask = torch.ones(B, T, device=DEVICE, dtype=torch.bool)
    ref = lp.detach() + 0.01 * torch.randn(B, T, device=DEVICE)
    for norm in (True, False):
        res = GRPOLoss(token_level_norm=norm)(lp, old, adv, mask, ref_logprobs=ref)
        for k, v in res.metrics.items():
            assert torch.isfinite(torch.tensor(v)), (k, v)
        res.loss.backward()
    pl = torch.randn(4, device=DEVICE, requires_grad=True)
    pr = torch.randn(4, device=DEVICE, requires_grad=True)
    rl = torch.randn(4, device=DEVICE)
    rr = torch.randn(4, device=DEVICE)
    r0 = DPOLoss(nll_alpha=0.0)(pl, pr, rl, rr)
    assert r0.metrics['loss/nll_term'] == 0.0
    assert r0.metrics['loss/total'] == pytest.approx(r0.metrics['loss/core'])
    r1 = DPOLoss(nll_alpha=0.1)(pl, pr, rl, rr)
    for k, v in r1.metrics.items():
        assert torch.isfinite(torch.tensor(v)), (k, v)


def test_lazy_parquet_row_group_access(tmp_path):
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    from codon.data.flatdata import FlatDataset

    table = pa.table({'id': list(range(10)), 'text': [f't{i}' for i in range(10)]})
    path = tmp_path / 'data.parquet'
    pq.write_table(table, path, row_group_size=3)
    lazy = FlatDataset(str(path), in_memory=False)
    mem = FlatDataset(str(path), in_memory=True)
    assert lazy.fields == mem.fields
    for i in range(10):
        assert lazy[i] == mem[i]
        assert lazy.get_value(i, 'text') == f't{i}'
    assert lazy['text'][7] == 't7'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton manifold kernels need CUDA')
@pytest.mark.parametrize('rule', ['near', 'far'])
def test_manifold_linear_kernel_matches_torch(rule):
    from codon.ops.manifold import riemannian_manifold_linear

    torch.manual_seed(0)
    B, I, O = 4, 8, 6
    x = torch.randn(B, I, device='cuda')
    w = torch.randn(O, I, device='cuda')
    scale = torch.randn(O, device='cuda')
    bias = torch.randn(O, device='cuda')
    kappa = torch.tensor(2.0, device='cuda', requires_grad=True)
    lam = torch.tensor(0.3, device='cuda', requires_grad=True)
    xt = x.clone().requires_grad_(True)
    wt = w.clone().requires_grad_(True)
    st = scale.clone().requires_grad_(True)
    bt = bias.clone().requires_grad_(True)
    out_t = riemannian_manifold_linear(xt, wt, kappa, lam, st, bt, rule=rule, op='triton')
    k2 = kappa.detach().clone().requires_grad_(True)
    l2 = lam.detach().clone().requires_grad_(True)
    xp = x.clone().requires_grad_(True)
    wp = w.clone().requires_grad_(True)
    sp = scale.clone().requires_grad_(True)
    bp = bias.clone().requires_grad_(True)
    out_p = riemannian_manifold_linear(xp, wp, k2, l2, sp, bp, rule=rule, op='pytorch')
    assert torch.allclose(out_t, out_p, atol=1e-5, rtol=1e-4)
    g = torch.randn_like(out_t)
    gt = torch.autograd.grad(out_t, (xt, wt, kappa, lam, st, bt), g)
    gp = torch.autograd.grad(out_p, (xp, wp, k2, l2, sp, bp), g)
    for a, b in zip(gt, gp):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton manifold kernels need CUDA')
@pytest.mark.parametrize('rule', ['near', 'far'])
def test_manifold_conv_kernel_matches_torch(rule):
    from codon.ops.manifold import riemannian_manifold_conv2d

    torch.manual_seed(0)
    B, C, H, W, O = 2, 3, 6, 6, 4
    x = torch.randn(B, C, H, W, device='cuda')
    w = torch.randn(O, C, 3, 3, device='cuda')
    wones = torch.ones(1, C, 3, 3, device='cuda')
    scale = torch.randn(O, device='cuda')
    bias = torch.randn(O, device='cuda')
    kappa = torch.tensor(2.0, device='cuda', requires_grad=True)
    lam = torch.tensor(0.3, device='cuda', requires_grad=True)
    xt = x.clone().requires_grad_(True)
    wt = w.clone().requires_grad_(True)
    st = scale.clone().requires_grad_(True)
    bt = bias.clone().requires_grad_(True)
    out_t = riemannian_manifold_conv2d(xt, wt, wones, kappa, lam, st, bt, rule=rule, op='triton')
    k2 = kappa.detach().clone().requires_grad_(True)
    l2 = lam.detach().clone().requires_grad_(True)
    xp = x.clone().requires_grad_(True)
    wp = w.clone().requires_grad_(True)
    sp = scale.clone().requires_grad_(True)
    bp = bias.clone().requires_grad_(True)
    out_p = riemannian_manifold_conv2d(xp, wp, wones, k2, l2, sp, bp, rule=rule, op='pytorch')
    assert torch.allclose(out_t, out_p, atol=1e-5, rtol=1e-4)
    g = torch.randn_like(out_t)
    gt = torch.autograd.grad(out_t, (xt, wt, kappa, lam, st, bt), g)
    gp = torch.autograd.grad(out_p, (xp, wp, k2, l2, sp, bp), g)
    for a, b in zip(gt, gp):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
