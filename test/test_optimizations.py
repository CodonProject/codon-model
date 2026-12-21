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


def test_sampler_greedy_top_k_one_fast_path():
    from codon.model.sampler import Sampler

    torch.manual_seed(0)
    logits = torch.randn(4, 33, device=DEVICE)
    ids = torch.randint(0, 33, (4, 7), device=DEVICE)
    greedy = Sampler(temperature=0.7, top_k=1, top_p=0.9, repetition_penalty=1.1)(logits, ids)
    expected = Sampler(temperature=0.7, top_k=1, top_p=None, repetition_penalty=1.1)(logits, ids)
    assert torch.equal(greedy, expected)
    assert greedy.shape == (4, 1)


def test_chunked_token_stream_drains_large_record_in_order():
    from codon.data.chunked import ChunkedTokenStream

    records = [[1, 2, 3, 4, 5], [6, 7], list(range(8, 23)), [23]]
    stream = ChunkedTokenStream(records, chunk_len=8, batch_size=2, seq_len=3, eos_token_id=99)
    chunks = list(stream.iter_from(0))
    rebuilt = []
    for inputs, labels in chunks:
        assert inputs.shape == (2, 3) and labels.shape == (2, 3)
        # Same chunk is inputs[:, :3] and labels = chunk[:, 1:]; recover chunk[:, 3]
        # from labels[:, 2]. Rebuild row-major order.
        for row in range(2):
            rebuilt.append(int(inputs[row, 0]))
            rebuilt.append(int(inputs[row, 1]))
            rebuilt.append(int(inputs[row, 2]))
            rebuilt.append(int(labels[row, 2]))
    # Rebuild the expected stream from the source records (each followed by EOS).
    expected = []
    for r in records:
        expected.extend(r)
        expected.append(99)
    consumed = 2 * 4 * len(chunks)
    assert rebuilt == expected[:consumed]
    assert stream.state_dict()['token_buffer'] == expected[consumed:]


def test_message_mask_slice_operations():
    from codon.utils.session import Message

    m = Message([1, 2, 3, 4, 5])
    m.mask_before(2)
    assert m.ignore_mask == [True, True, False, False, False]
    m.unmask_all()
    m.mask_after(2)
    assert m.ignore_mask == [False, False, True, True, True]
    m.unmask_all()
    m.mask_between(1, 3, include_boundaries=(True, True))
    assert m.ignore_mask == [False, True, True, True, False]
    m.unmask_between(1, 3, include_boundaries=(True, True))
    assert m.ignore_mask == [False] * 5


def test_growing_layer_caches_match_torch_cat():
    from codon.model.cache import (
        TensorLayerCache, FourierLayerCache, CSALayerCache, HCALayerCache,
    )

    torch.manual_seed(0)
    # TensorLayerCache with concat_dim=1 and concat_dim=2
    for dim in (1, 2):
        cache = TensorLayerCache(concat_dim=dim)
        ref = None
        for n in (3, 5, 1, 70):
            shape = [2, 4, 7]
            shape[dim] = n
            chunk = torch.randn(shape, device=DEVICE)
            got = cache.update(chunk)
            ref = chunk if ref is None else torch.cat([ref, chunk], dim=dim)
            assert torch.equal(got, ref)
            assert torch.equal(cache.tensor, ref)
            assert cache.seq_length == ref.shape[dim]
        cache.reset()
        assert cache.tensor is None and cache.seq_length == 0

    fc = FourierLayerCache()
    v_ref = g_ref = None
    for n in (2, 3, 9):
        conv = torch.randn(2, 8, 3, device=DEVICE)
        v = torch.randn(2, 4, n, 8, device=DEVICE)
        g = torch.randn(2, 4, n, 8, device=DEVICE)
        _, vc, gc = fc.update(conv, v, g)
        v_ref = v if v_ref is None else torch.cat([v_ref, v], dim=2)
        g_ref = g if g_ref is None else torch.cat([g_ref, g], dim=2)
        assert torch.equal(vc, v_ref) and torch.equal(gc, g_ref)
        assert fc.seq_length == v_ref.shape[2]

    cc = CSALayerCache()
    ref = None
    for n in (2, 3, 70):
        chunk = torch.randn(2, n, 16, device=DEVICE)
        got = cc.update(chunk)
        ref = chunk if ref is None else torch.cat([ref, chunk], dim=1)
        assert torch.equal(got, ref) and cc.seq_length == ref.shape[1]

    hc = HCALayerCache()
    ref_q = ref_m = ref_s = ref_raw = None
    for n in (2, 5):
        q = torch.randn(2, n, 8, device=DEVICE)
        mn = torch.randn(2, n, 1, device=DEVICE)
        sc = torch.randn(2, n, 1, device=DEVICE)
        qv, mv, sv = hc.update_fp4(q, mn, sc, n)
        ref_q = q if ref_q is None else torch.cat([ref_q, q], dim=1)
        ref_m = mn if ref_m is None else torch.cat([ref_m, mn], dim=1)
        ref_s = sc if ref_s is None else torch.cat([ref_s, sc], dim=1)
        assert torch.equal(qv, ref_q) and torch.equal(mv, ref_m) and torch.equal(sv, ref_s)
        raw = torch.randn(2, n, 8, device=DEVICE)
        rv = hc.update_raw(raw)
        ref_raw = raw if ref_raw is None else torch.cat([ref_raw, raw], dim=1)
        assert torch.equal(rv, ref_raw)


def test_kv_cache_attention_mask_incremental_updates():
    from codon.model.cache import KVLayerCache

    cache = KVLayerCache()
    cache.update(torch.randn(1, 2, 3, 8, device=DEVICE), torch.randn(1, 2, 3, 8, device=DEVICE), dim=2)
    cap = cache.capacity
    m = cache.attention_mask()
    assert torch.equal(m[0, 0, 0, :3], torch.zeros(3, device=DEVICE, dtype=m.dtype))
    assert torch.isneginf(m[0, 0, 0, 3:cap]).all()
    cache.enable_static_window(capacity=cap)
    cache.set_length(0)
    m0 = cache.attention_mask()
    assert torch.isneginf(m0).all()
    cache.set_length(5)
    m5 = cache.attention_mask()
    assert torch.equal(m5[0, 0, 0, :5], torch.zeros(5, device=DEVICE, dtype=m5.dtype))
    assert torch.isneginf(m5[0, 0, 0, 5:cap]).all()
    cache.set_length(2)
    m2 = cache.attention_mask()
    assert torch.equal(m2[0, 0, 0, :2], torch.zeros(2, device=DEVICE, dtype=m2.dtype))
    assert torch.isneginf(m2[0, 0, 0, 2:cap]).all()


def test_timestep_sinusoidal_embedding_matches_reference():
    from codon.block.embedding import TimestepSinusoidalEmbedding
    import math

    torch.manual_seed(0)
    t = torch.tensor([0.0, 1.5, 17.0], device=DEVICE)
    for dim in (5, 8):
        emb_module = TimestepSinusoidalEmbedding(dim, max_period=10000).to(DEVICE)
        out = emb_module.get_embedding(t)
        half = dim // 2
        exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=DEVICE) / half
        arg = t.float()[:, None] * torch.exp(exponent)[None, :]
        ref = torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)
        if dim % 2:
            ref = torch.cat([ref, torch.zeros(t.size(0), 1, device=DEVICE)], dim=-1)
        assert torch.allclose(out, ref, atol=1e-6)
        out_int = emb_module.get_embedding(7)
        assert out_int.shape == (1, dim) and torch.isfinite(out_int).all()


def test_json_constraint_mask_does_not_modify_input():
    from codon.model.grammar import TokenVocab, JSONConstraint

    texts = {0: '{', 1: '}', 2: ' ', 3: '"', 4: ':', 5: 'a', 6: '1'}
    vocab = TokenVocab(texts, vocab_size=7)
    constraint = JSONConstraint(vocab, mode='object')
    torch.manual_seed(0)
    logits = torch.randn(2, 7, device=DEVICE)
    original = logits.clone()
    out = constraint.mask_logits(logits)
    assert torch.equal(logits, original)
    allowed = [i for i in constraint.allowed_token_ids(0) if i < 7]
    for i in range(7):
        if i in allowed:
            assert torch.equal(out[0, i], original[0, i])
        else:
            assert torch.isneginf(out[0, i])


def test_grad_norm_and_auto_clip_single_pass():
    from codon.mixins.diagnostics import DiagnosticsMixin
    from codon.mixins.parameters import ParameterMixin
    from codon.mixins.training import TrainingUtilsMixin

    class _Net(ParameterMixin, DiagnosticsMixin, TrainingUtilsMixin, torch.nn.Module):
        pass

    torch.manual_seed(0)
    net = _Net().to(DEVICE)
    net.a = torch.nn.Linear(8, 8, device=DEVICE)
    net.b = torch.nn.Linear(8, 4, device=DEVICE)
    x = torch.randn(3, 8, device=DEVICE)
    (net.b(net.a(x)) ** 2).mean().backward()

    grads = [p.grad for p in net.parameters() if p.grad is not None]
    expected = torch.sqrt(sum((g.float() ** 2).sum() for g in grads)).item()
    got = net.grad_norm
    assert isinstance(got, float)
    assert got == pytest.approx(expected, rel=1e-5)

    # auto mode: one norm pass, then clip to the adaptive threshold.
    ret = net.clip_grad_norm('auto', auto_multiplier=0.5)
    scaled = torch.nn.utils.get_total_norm(
        [p.grad for p in net.parameters() if p.grad is not None], 2.0
    ).item()
    assert scaled == pytest.approx(0.5 * expected, rel=1e-4)
    assert float(ret) == pytest.approx(expected, rel=1e-5)
    assert net._grad_norm_ema == pytest.approx(expected, rel=1e-5)
    # Non-auto mode still clips like torch.
    net.zero_grad()
    (net.b(net.a(x)) ** 2).mean().backward()
    net.clip_grad_norm(0.1)
    clipped = torch.nn.utils.get_total_norm(
        [p.grad for p in net.parameters() if p.grad is not None], 2.0
    ).item()
    assert clipped == pytest.approx(0.1, rel=1e-4)


def test_sobel_and_lab_constants_are_cached():
    from codon.ops.filters import _sobel_kernels, compute_image_gradients
    from codon.ops.color import _lab_constants, rgb_to_lab

    dev = torch.device('cpu')
    assert _sobel_kernels(dev)[0] is _sobel_kernels(dev)[0]
    assert _lab_constants(dev, torch.float32)[0] is _lab_constants(dev, torch.float32)[0]
    torch.manual_seed(0)
    img = torch.rand(1, 3, 8, 8)
    g1 = compute_image_gradients(img)
    g2 = compute_image_gradients(img)
    assert all(torch.equal(a, b) for a, b in zip(g1, g2))
    lab1 = rgb_to_lab(img)
    lab2 = rgb_to_lab(img)
    assert torch.equal(lab1, lab2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='QAT int8/int4 GEMM needs CUDA')
def test_qat_weight_cache_invalidation_and_backward():
    from codon.qat.int8_linear import Int8Linear, fused_gate_up
    from codon.qat.int4_linear import Int4Linear, fused_gate_up_int4

    dev, dt = 'cuda', torch.bfloat16
    torch.manual_seed(0)

    def _check_single(cls, force_name, x):
        layer = cls(64, 128, **{force_name: True}).to(dev, dt)
        x = x.clone().requires_grad_(True)
        y = layer(x)
        assert layer._wq_cache is not None
        cached = layer._wq_cache[1]
        assert not cached.requires_grad and cached.grad_fn is None
        y2 = layer(x)                      # fresh graph must not reuse the old one
        assert layer._wq_cache[1] is cached
        y.sum().backward()
        layer.weight.grad = None
        y2.sum().backward()               # would fail if a cached tensor pinned old graph
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
        with torch.no_grad():
            layer.weight.add_(0.01)
        y3 = layer(x.detach())
        assert layer._wq_cache[1] is not cached
        fresh = cls(64, 128, **{force_name: True}).to(dev, dt)
        fresh.load_state_dict(layer.state_dict())
        with torch.no_grad():
            assert torch.equal(y3, fresh(x.detach()))
        layer.freeze()
        assert layer._wq_cache is None and layer._fused_cache is None
        layer.unfreeze()
        return layer

    x = torch.randn(32, 64, device=dev, dtype=dt)
    _check_single(Int8Linear, 'force_int8', x)
    _check_single(Int4Linear, 'force_int4', x)

    def _check_pair(cls, fuse, force_name):
        gate = cls(64, 128, **{force_name: True}).to(dev, dt)
        up = cls(64, 128, **{force_name: True}).to(dev, dt)
        xx = x.clone().requires_grad_(True)
        g1, u1 = fuse(gate, up, xx)
        assert gate._fused_cache is not None
        cached = gate._fused_cache[1]
        g2, u2 = fuse(gate, up, xx)
        assert gate._fused_cache[1] is cached
        (g1 + u1).sum().backward()
        gate.weight.grad = up.weight.grad = None
        (g2 + u2).sum().backward()
        assert torch.isfinite(gate.weight.grad).all() and torch.isfinite(up.weight.grad).all()
        with torch.no_grad():
            gate.weight.add_(0.01)
            up.weight.add_(0.01)
        g3, u3 = fuse(gate, up, xx.detach())
        assert gate._fused_cache[1] is not cached
        fresh_g = cls(64, 128, **{force_name: True}).to(dev, dt)
        fresh_u = cls(64, 128, **{force_name: True}).to(dev, dt)
        fresh_g.load_state_dict(gate.state_dict())
        fresh_u.load_state_dict(up.state_dict())
        with torch.no_grad():
            rg, ru = fuse(fresh_g, fresh_u, xx.detach())
            assert torch.equal(g3, rg) and torch.equal(u3, ru)

    _check_pair(Int8Linear, fused_gate_up, 'force_int8')
    _check_pair(Int4Linear, fused_gate_up_int4, 'force_int4')
