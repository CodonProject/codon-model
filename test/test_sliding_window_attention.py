'''Sliding-window attention tests (apply_attention and MultiHeadAttention).

Window semantics: ``window_size`` is a maximum index distance.
Causal: query ``i`` attends to ``j in [i - window_size, i]`` (``window_size + 1``
tokens including itself); non-causal: ``|i - j| <= window_size``. Queries are
right-bottom aligned with keys when ``tgt_len != src_len``.
'''
import unittest

import torch

from codon.block.attention.mha import MultiHeadAttention
from codon.model.cache import KVLayerCache
from codon.ops.attention import apply_attention


def _reference_attention(q, k, v, causal=True, mask=None, window_size=None,
                         q_end=None):
    '''fp64 reference: optional padding mask + causal/window mask, right-bottom aligned.'''
    tgt_len, src_len = q.shape[-2], k.shape[-2]
    scores = torch.matmul(q.double(), k.double().transpose(-2, -1)) / (q.shape[-1] ** 0.5)
    q_end = src_len if q_end is None else q_end
    device = scores.device
    q_pos = torch.arange(tgt_len, device=device).unsqueeze(1) + (q_end - tgt_len)
    k_pos = torch.arange(src_len, device=device).unsqueeze(0)
    if causal:
        keep = k_pos <= q_pos
    else:
        keep = torch.ones((tgt_len, src_len), dtype=torch.bool, device=device)
    if window_size is not None:
        if causal:
            keep = keep & (k_pos >= q_pos - window_size)
        else:
            keep = keep & ((k_pos - q_pos).abs() <= window_size)
    scores = scores.masked_fill(~keep, float('-inf'))
    if mask is not None:
        pad = mask.view(mask.shape[0], 1, 1, mask.shape[-1]).bool()
        scores = scores.masked_fill(~pad, float('-inf'))
    return torch.matmul(torch.softmax(scores, dim=-1), v.double())


class TestApplyAttentionWindow(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.b, self.h, self.d = 2, 3, 16
        self.seq = 11
        self.q = torch.randn(self.b, self.h, self.seq, self.d)
        self.k = torch.randn(self.b, self.h, self.seq, self.d)
        self.v = torch.randn(self.b, self.h, self.seq, self.d)

    def _check(self, causal, window, tgt_len=None, mask=None):
        tgt_len = tgt_len or self.seq
        q = self.q[:, :, :tgt_len]
        src = self.seq
        out = apply_attention(
            q, self.k, self.v, attention_mask=mask, is_causal=causal,
            window_size=window,
        ).output
        ref = _reference_attention(q, self.k, self.v, causal=causal, mask=mask,
                                   window_size=window)
        self.assertLess(float((out.double() - ref).abs().max()), 1e-5)

    def test_causal_matches_reference(self):
        for window in (0, 1, 4, 10):
            with self.subTest(window=window):
                self._check(True, window)

    def test_non_causal_matches_reference(self):
        for window in (0, 2, 5, 10):
            with self.subTest(window=window):
                self._check(False, window)

    def test_full_window_matches_no_window(self):
        for causal in (True, False):
            for window in (self.seq - 1, self.seq, self.seq + 5):
                with self.subTest(causal=causal, window=window):
                    plain = apply_attention(self.q, self.k, self.v, is_causal=causal).output
                    out = apply_attention(
                        self.q, self.k, self.v, is_causal=causal, window_size=window
                    ).output
                    self.assertLess(float((out - plain).abs().max()), 1e-6)

    def test_chunked_prefill_alignment(self):
        # tgt_len < src_len: queries correspond to the LAST tgt_len positions.
        for causal in (True, False):
            for tgt_len in (1, 3, 7):
                with self.subTest(causal=causal, tgt_len=tgt_len):
                    self._check(causal, 3, tgt_len=tgt_len)

    def test_decode_single_query_sees_window(self):
        # tgt_len == 1: only the last window_size + 1 keys may contribute.
        out = apply_attention(
            self.q[:, :, -1:], self.k, self.v, is_causal=True, window_size=2
        ).output
        ref = _reference_attention(
            self.q[:, :, -1:], self.k, self.v, causal=True, window_size=2
        )
        self.assertLess(float((out.double() - ref).abs().max()), 1e-5)

    def test_padding_mask_combined_with_window(self):
        mask = torch.ones(self.b, self.seq, dtype=torch.bool)
        mask[:, -1] = False
        mask[1, -3:] = False
        for causal in (True, False):
            with self.subTest(causal=causal):
                self._check(causal, 3, mask=mask)

    def test_output_attentions_respects_window(self):
        q = torch.randn(1, 2, 9, 8)
        k = torch.randn(1, 2, 9, 8)
        v = torch.randn(1, 2, 9, 8)
        w = apply_attention(
            q, k, v, output_attentions=True, is_causal=True, window_size=2
        ).attention_weights
        self.assertEqual(tuple(w.shape), (1, 2, 9, 9))
        # Row sum is 1, and entries outside [i-2, i] are exactly zero.
        self.assertLess(float((w.sum(-1) - 1.0).abs().max()), 1e-5)
        outside = torch.zeros(9, 9, dtype=torch.bool)
        for i in range(9):
            for j in range(9):
                outside[i, j] = not (i - 2 <= j <= i)
        self.assertEqual(float(w[..., outside].abs().max()), 0.0)


class TestMultiHeadAttentionWindow(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.dim, self.heads, self.kv_heads = 64, 4, 2
        self.seq = 10

    def _model(self, **kwargs):
        m = MultiHeadAttention(
            hidden_size=self.dim, num_heads=self.heads, num_kv_heads=self.kv_heads,
            use_qk_norm=False, dropout=0.0, **kwargs,
        )
        m.eval()
        return m

    def test_window_full_equals_default(self):
        x = torch.randn(2, self.seq, self.dim)
        for causal in (True, False):
            base = self._model(is_causal=causal)
            for window in (self.seq - 1, self.seq + 2):
                with self.subTest(causal=causal, window=window):
                    wm = self._model(is_causal=causal, window_size=window)
                    wm.load_state_dict(base.state_dict())
                    a = base(x).output
                    b = wm(x).output
                    self.assertLess(float((a - b).abs().max()), 1e-6)

    def test_window_zero_causal_attends_to_self_only(self):
        m = self._model(is_causal=True, window_size=0)
        x = torch.randn(2, self.seq, self.dim)
        out = m(x).output
        # With window_size=0 every query only sees itself: output = o_proj(v_proj(x)).
        v = m.v_proj(x)
        v = v.view(-1, self.seq, m.num_kv_heads, m.head_dim)
        v = v.repeat_interleave(m.num_heads // m.num_kv_heads, dim=2)
        v = v.reshape(-1, self.seq, m.num_heads * m.head_dim)
        ref = m.o_proj(v)
        self.assertLess(float((out - ref).abs().max()), 1e-5)

    def test_window_decode_with_dynamic_cache(self):
        # Incremental cache decode must match the full-sequence forward.
        m = self._model(is_causal=True, window_size=2)
        x = torch.randn(1, self.seq, self.dim)
        full = m(x, past_key_value=None)
        cache = KVLayerCache()
        for i in range(self.seq):
            step = m(x[:, i:i + 1], past_key_value=cache).output
            self.assertLess(float((step - full.output[:, i:i + 1]).abs().max()), 1e-5)

    def test_gradient_flows_through_window(self):
        m = self._model(is_causal=True, window_size=2)
        x = torch.randn(2, self.seq, self.dim, requires_grad=True)
        out = m(x).output
        out.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().max()), 0.0)

    def test_invalid_window_size_raises(self):
        for bad in (-1, 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self._model(window_size=bad)

    def test_window_with_gqa_and_fused_qkv(self):
        x = torch.randn(2, self.seq, self.dim)
        m1 = self._model(is_causal=True, window_size=3, native_gqa=False)
        m2 = self._model(is_causal=True, window_size=3, native_gqa=True)
        m2.load_state_dict(m1.state_dict())
        self.assertLess(float((m1(x).output - m2(x).output).abs().max()), 1e-5)
        mf = self._model(is_causal=True, window_size=3, fuse_qkv=True)
        state = dict(m1.state_dict())
        qkv = torch.cat([
            state[f'{k}_proj.weight'] for k in ('q', 'k', 'v')
        ], dim=0)
        qkv_b = torch.cat([
            state[f'{k}_proj.bias'] for k in ('q', 'k', 'v')
        ], dim=0)
        state['qkv_proj.weight'] = qkv
        state['qkv_proj.bias'] = qkv_b
        for name in list(state):
            if name.startswith(('q_proj.', 'k_proj.', 'v_proj.')):
                del state[name]
        mf.load_state_dict(state)
        self.assertLess(float((m1(x).output - mf(x).output).abs().max()), 1e-5)

    def test_static_window_decode_matches_eager(self):
        # Fixed-shape CUDA-Graph decode path: cache mask + sliding-window mask combine.
        m = self._model(is_causal=True, window_size=3)
        x = torch.randn(1, 14, self.dim)
        full = m(x).output
        cache = KVLayerCache()
        cache.enable_static_window(capacity=32)
        for i in range(14):
            cache.set_length(i)
            step = m(x[:, i:i + 1], past_key_value=cache).output
            self.assertLess(float((step - full[:, i:i + 1]).abs().max()), 1e-5)


class TestKVWindowTrimming(unittest.TestCase):
    def test_cache_retains_window_plus_new_tokens(self):
        # Chunked updates: the cache keeps the previous `window` tokens plus the
        # whole newly appended chunk, while seq_length stays the absolute count.
        cache = KVLayerCache(min_grow=4)
        k = torch.arange(12, dtype=torch.float32).view(1, 1, 12, 1)
        v = k + 100.0
        for i in range(0, 12, 4):
            kc, vc = cache.update(
                k[:, :, i:i + 4], v[:, :, i:i + 4], window_size=2
            )
            total = i + 4
            keep = min(total, 2 + 4)
            self.assertEqual(cache.seq_length, total)
            self.assertEqual(cache.retained_length, keep)
            self.assertEqual(kc.shape[2], keep)
            self.assertTrue(torch.equal(kc, k[:, :, total - keep:total]))
            self.assertTrue(torch.equal(vc, v[:, :, total - keep:total]))

    def test_decode_keeps_only_window_plus_one(self):
        cache = KVLayerCache()
        k = torch.arange(10, dtype=torch.float32).view(1, 1, 10, 1)
        for i in range(10):
            kc, _ = cache.update(
                k[:, :, i:i + 1], k[:, :, i:i + 1], window_size=2
            )
            self.assertEqual(cache.seq_length, i + 1)
            self.assertEqual(cache.retained_length, min(i + 1, 3))
        self.assertTrue(torch.equal(kc, k[:, :, 7:10]))

    def test_negative_window_raises(self):
        cache = KVLayerCache()
        k = torch.zeros(1, 1, 1, 4)
        with self.assertRaises(ValueError):
            cache.update(k, k, window_size=-1)


class TestWindowKVDecodeTrimming(unittest.TestCase):
    def _model(self, **kwargs):
        m = MultiHeadAttention(
            hidden_size=64, num_heads=4, num_kv_heads=2,
            use_qk_norm=False, dropout=0.0, **kwargs,
        )
        m.eval()
        return m

    def test_decode_cache_is_bounded_and_matches_full(self):
        torch.manual_seed(2)
        x = torch.randn(1, 16, 64)
        for causal in (True, False):
            for window in (0, 2, 4):
                with self.subTest(causal=causal, window=window):
                    m = self._model(is_causal=causal, window_size=window)
                    cache = KVLayerCache()
                    for i in range(x.shape[1]):
                        step = m(x[:, i:i + 1], past_key_value=cache).output
                        # In incremental decode only tokens up to i exist. For a
                        # non-causal model that equals running over the prefix x[:i+1].
                        ref = (
                            m(x[:, :i + 1]).output[:, -1:]
                            if not causal else m(x).output[:, i:i + 1]
                        )
                        self.assertLess(
                            float((step - ref).abs().max()), 1e-4
                        )
                        self.assertEqual(cache.seq_length, i + 1)
                        self.assertLessEqual(cache.retained_length, window + 1)

    def test_chunked_prefill_then_decode_with_trimming(self):
        torch.manual_seed(3)
        x = torch.randn(1, 20, 64)
        for causal in (True, False):
            with self.subTest(causal=causal):
                m = self._model(is_causal=causal, window_size=3)
                cache = KVLayerCache()
                out1 = m(x[:, :7], past_key_value=cache).output
                out2 = m(x[:, 7:15], past_key_value=cache).output
                # Chunk 2 sees prefix x[:15]; non-causal attention only sees
                # tokens available at stream time, so the reference is the
                # windowed forward over that prefix.
                ref2 = (
                    m(x[:, :15]).output[:, 7:15]
                    if not causal else m(x).output[:, 7:15]
                )
                self.assertLess(
                    float((out2 - ref2).abs().max()),
                    1e-4,
                )
                self.assertLess(
                    float((out1 - m(x[:, :7]).output).abs().max()), 1e-4
                )
                # retained = last `window` tokens of the first chunk + second chunk
                self.assertEqual(cache.retained_length, 3 + 8)
                for i in range(15, 20):
                    step = m(x[:, i:i + 1], past_key_value=cache).output
                    ref = (
                        m(x[:, :i + 1]).output[:, -1:]
                        if not causal else m(x).output[:, i:i + 1]
                    )
                    self.assertLess(
                        float((step - ref).abs().max()), 1e-4
                    )
                    self.assertLessEqual(cache.retained_length, 3 + 1)
                self.assertEqual(cache.seq_length, 20)


try:
    from codon.ops.attn_cuda import HAS_TRITON_GQA, triton_gqa_forward
except Exception:  # pragma: no cover - optional CUDA dependency
    HAS_TRITON_GQA = False
    triton_gqa_forward = None


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_TRITON_GQA,
    'CUDA + Triton required',
)
class TestTritonGQAWindow(unittest.TestCase):
    def _check(self, causal, window, lq, lkv, dtype=torch.float32):
        torch.manual_seed(4)
        b, hq, hkv, d = 1, 4, 2, 64
        q = torch.randn(b, hq, lq, d, device='cuda', dtype=dtype)
        k = torch.randn(b, hkv, lkv, d, device='cuda', dtype=dtype)
        v = torch.randn(b, hkv, lkv, d, device='cuda', dtype=dtype)
        out = triton_gqa_forward(
            q, k, v, is_causal=causal, window_size=window
        )
        kk = k.repeat_interleave(hq // hkv, dim=1)
        vv = v.repeat_interleave(hq // hkv, dim=1)
        ref = _reference_attention(
            q, kk, vv, causal=causal, window_size=window
        )
        tol = {torch.float32: 1e-4, torch.float16: 4e-3, torch.bfloat16: 2e-2}[dtype]
        self.assertLess(
            float((out.double() - ref).abs().max()), tol,
            msg=f'causal={causal} window={window} lq={lq} lkv={lkv} dtype={dtype}',
        )

    def test_window_causal_and_non_causal(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for causal in (True, False):
                for window in (0, 1, 5, 17, 200):
                    with self.subTest(dtype=dtype, causal=causal, window=window):
                        self._check(causal, window, 130, 130, dtype)

    def test_chunked_queries_right_bottom_aligned(self):
        for causal in (True, False):
            for window in (0, 3, 9):
                for lq, lkv in ((37, 130), (1, 130), (5, 12)):
                    with self.subTest(causal=causal, window=window, lq=lq, lkv=lkv):
                        self._check(causal, window, lq, lkv)

    def test_mha_window_dispatches_to_triton_kernel(self):
        from unittest import mock
        import codon.block.attention.mha as mha_module

        torch.manual_seed(5)
        for causal in (True, False):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(causal=causal, dtype=dtype):
                    m = MultiHeadAttention(
                        hidden_size=128, num_heads=4, num_kv_heads=2,
                        use_qk_norm=False, dropout=0.0, is_causal=causal,
                        window_size=5, use_triton=True,
                    ).cuda().to(dtype).eval()
                    m_ref = MultiHeadAttention(
                        hidden_size=128, num_heads=4, num_kv_heads=2,
                        use_qk_norm=False, dropout=0.0, is_causal=causal,
                        window_size=5, use_triton=False,
                    ).cuda().to(dtype).eval()
                    m_ref.load_state_dict(m.state_dict())
                    x = torch.randn(2, 40, 128, device='cuda', dtype=dtype)
                    calls = {'n': 0}
                    real = mha_module.triton_gqa_forward

                    def spy(*args, **kwargs):
                        calls['n'] += 1
                        return real(*args, **kwargs)

                    with torch.no_grad(), mock.patch.object(
                        mha_module, 'triton_gqa_forward', side_effect=spy
                    ):
                        out = m(x).output
                        ref = m_ref(x).output
                    self.assertEqual(calls['n'], 1)
                    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
                    self.assertLess(float((out - ref).abs().max()), tol)

    def test_mha_triton_with_trimmed_cache_chunked(self):
        # Triton prefill + dynamic cache trimming: kv_len = window + q_len, the
        # kernel's right-bottom alignment must match the trimmed key range.
        torch.manual_seed(6)
        for causal in (True, False):
            with self.subTest(causal=causal):
                m = MultiHeadAttention(
                    hidden_size=128, num_heads=4, num_kv_heads=2,
                    use_qk_norm=False, dropout=0.0, is_causal=causal,
                    window_size=3, use_triton=True,
                ).cuda().eval()
                m_ref = MultiHeadAttention(
                    hidden_size=128, num_heads=4, num_kv_heads=2,
                    use_qk_norm=False, dropout=0.0, is_causal=causal,
                    window_size=3, use_triton=False,
                ).cuda().eval()
                m_ref.load_state_dict(m.state_dict())
                x = torch.randn(1, 20, 128, device='cuda')
                cache, cache_ref = KVLayerCache(), KVLayerCache()
                with torch.no_grad():
                    out = torch.cat([
                        m(x[:, :7], past_key_value=cache).output,
                        m(x[:, 7:15], past_key_value=cache).output,
                        m(x[:, 15:19], past_key_value=cache).output,
                    ], dim=1)
                    ref = torch.cat([
                        m_ref(x[:, :7], past_key_value=cache_ref).output,
                        m_ref(x[:, 7:15], past_key_value=cache_ref).output,
                        m_ref(x[:, 15:19], past_key_value=cache_ref).output,
                    ], dim=1)
                self.assertEqual(cache.seq_length, 19)
                self.assertEqual(cache.retained_length, 7)
                self.assertLess(float((out - ref).abs().max()), 1e-4)


if __name__ == '__main__':
    unittest.main()
