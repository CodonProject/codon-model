'''
Tests for the Triton GQA single-query (decode) kernel and its dispatch from
`MultiHeadAttention` (q_len == 1) with sliding-window support.
'''
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codon.block.attention.mha import MultiHeadAttention
from codon.model.cache import KVLayerCache

try:
    from codon.ops.attn_cuda import HAS_TRITON_GQA, triton_gqa_decode
except Exception:  # pragma: no cover - optional CUDA dependency
    HAS_TRITON_GQA = False
    triton_gqa_decode = None


def _decode_reference(q, k, v, window_size=None):
    '''fp64 reference for one query (right-bottom aligned at the last key).'''
    group = q.shape[1] // k.shape[1]
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    lkv = k.shape[-2]
    q_pos = lkv - 1
    scores = torch.matmul(q.double(), k.double().transpose(-2, -1)) / (q.shape[-1] ** 0.5)
    idx = torch.arange(lkv, device=k.device)
    keep = idx <= q_pos
    if window_size is not None:
        keep = keep & (idx >= q_pos - window_size)
    scores = scores.masked_fill(~keep.view(1, 1, 1, lkv), float('-inf'))
    return torch.matmul(torch.softmax(scores, dim=-1), v.double())


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_TRITON_GQA,
    'CUDA + Triton required',
)
class TestTritonGQADecode(unittest.TestCase):
    def _check(self, dtype, batch, hq, hkv, d, lkv, window, causal=True):
        torch.manual_seed(11)
        q = torch.randn(batch, hq, 1, d, device='cuda', dtype=dtype)
        k = torch.randn(batch, hkv, lkv, d, device='cuda', dtype=dtype)
        v = torch.randn(batch, hkv, lkv, d, device='cuda', dtype=dtype)
        out = triton_gqa_decode(q, k, v, is_causal=causal, window_size=window)
        ref = _decode_reference(q, k, v, window_size=window)
        tol = {torch.float32: 1e-4, torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(out.dtype, q.dtype)
        self.assertLess(
            float((out.double() - ref).abs().max()), tol,
            msg=f'dtype={dtype} hq={hq} hkv={hkv} d={d} lkv={lkv} window={window} causal={causal}',
        )

    def test_decode_dtypes_and_windows(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for causal in (True, False):
                for window in (None, 0, 1, 7, 63, 64, 65, 129):
                    with self.subTest(dtype=dtype, causal=causal, window=window):
                        self._check(dtype, 2, 8, 2, 64, 130, window, causal)

    def test_decode_head_dims_and_mha(self):
        cases = (
            (64, 4, 4, 1),
            (64, 8, 2, 200),
            (128, 8, 1, 130),
            (256, 4, 2, 130),
            (256, 4, 2, 1024),
        )
        for d, hq, hkv, lkv in cases:
            with self.subTest(d=d, hq=hq, hkv=hkv, lkv=lkv):
                self._check(torch.bfloat16, 2, hq, hkv, d, lkv, 33, True)

    def test_decode_split_kv(self):
        # Long key ranges split keys across programs (flash-decoding style) and
        # combine fp32 partial softmax statistics in a second kernel.
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for lkv, window in ((600, None), (1200, 600), (1500, 300), (2048, None)):
                with self.subTest(dtype=dtype, lkv=lkv, window=window):
                    self._check(dtype, 1, 4, 2, 64, lkv, window, True)

    def test_decode_window_skips_out_of_window_keys(self):
        torch.manual_seed(12)
        b, hq, hkv, d, lkv = 1, 4, 2, 64, 200
        q = torch.randn(b, hq, 1, d, device='cuda')
        k = torch.randn(b, hkv, lkv, d, device='cuda')
        v = torch.randn(b, hkv, lkv, d, device='cuda')
        out = triton_gqa_decode(q, k, v, window_size=10)
        k2, v2 = k.clone(), v.clone()
        # Window is [lkv - 1 - 10, lkv - 1] = [189, 199]; earlier keys must not
        # influence the output at all.
        k2[:, :, :150] = 123.0
        v2[:, :, :150] = -456.0
        out2 = triton_gqa_decode(q, k2, v2, window_size=10)
        self.assertTrue(torch.equal(out, out2))

    def test_decode_validation(self):
        q = torch.randn(1, 4, 2, 64, device='cuda')
        k = torch.randn(1, 2, 10, 64, device='cuda')
        v = torch.randn(1, 2, 10, 64, device='cuda')
        with self.assertRaises(ValueError):
            triton_gqa_decode(q, k, v)  # q_len == 2
        with self.assertRaises(ValueError):
            triton_gqa_decode(q[:, :, :1], k, v, window_size=-1)
        with self.assertRaises(TypeError):
            triton_gqa_decode(q[:, :, :1], k, v, window_size=True)
        with self.assertRaises(TypeError):
            triton_gqa_decode(q[:, :, :1].to(torch.float64), k, v)
        with self.assertRaises(NotImplementedError):
            triton_gqa_decode(q[:, :, :1].cpu(), k.cpu(), v.cpu())
        qg = q[:, :, :1].requires_grad_(True)
        with self.assertRaises(RuntimeError):
            triton_gqa_decode(qg, k, v)

    def test_decode_mha_integration(self):
        from unittest import mock
        import codon.block.attention.mha as mha_module

        torch.manual_seed(13)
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
                    x = torch.randn(2, 20, 128, device='cuda', dtype=dtype)
                    cache, cache_ref = KVLayerCache(), KVLayerCache()
                    with torch.no_grad():
                        m(x[:, :12], past_key_value=cache)
                        m_ref(x[:, :12], past_key_value=cache_ref)
                        calls = {'n': 0}
                        real = mha_module.triton_gqa_decode

                        def spy(*args, **kwargs):
                            calls['n'] += 1
                            return real(*args, **kwargs)

                        with mock.patch.object(
                            mha_module, 'triton_gqa_decode', side_effect=spy
                        ):
                            out = m(x[:, 12:13], past_key_value=cache).output
                        ref = m_ref(x[:, 12:13], past_key_value=cache_ref).output
                    self.assertEqual(calls['n'], 1)
                    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
                    self.assertLess(float((out - ref).abs().max()), tol)
                    self.assertEqual(cache.seq_length, 13)
                    self.assertEqual(cache.retained_length, 6)

    def test_decode_full_sequence_matches_forward(self):
        # Chunked prefill then Triton decode with a dynamic cache must match a
        # plain full-sequence forward (all chunks through the Triton prefill or
        # decode path as appropriate).
        torch.manual_seed(14)
        for causal in (True, False):
            for window in (None, 5):
                with self.subTest(causal=causal, window=window):
                    m = MultiHeadAttention(
                        hidden_size=128, num_heads=4, num_kv_heads=2,
                        use_qk_norm=False, dropout=0.0, is_causal=causal,
                        window_size=window, use_triton=True,
                    ).cuda().eval()
                    m_ref = MultiHeadAttention(
                        hidden_size=128, num_heads=4, num_kv_heads=2,
                        use_qk_norm=False, dropout=0.0, is_causal=causal,
                        window_size=window, use_triton=False,
                    ).cuda().eval()
                    m_ref.load_state_dict(m.state_dict())
                    x = torch.randn(2, 24, 128, device='cuda')
                    cache = KVLayerCache()
                    with torch.no_grad():
                        outs = [m(x[:, :10], past_key_value=cache).output]
                        for i in range(10, 24):
                            outs.append(m(x[:, i:i + 1], past_key_value=cache).output)
                        out = torch.cat(outs, dim=1)
                        if causal:
                            ref = m_ref(x).output
                        else:
                            # Streaming (right-bottom aligned) non-causal only sees
                            # keys up to the current token, so compare each step
                            # with a full forward over the prefix up to it.
                            refs = [m_ref(x[:, :10]).output]
                            refs += [m_ref(x[:, :i + 1]).output[:, -1:] for i in range(10, 24)]
                            ref = torch.cat(refs, dim=1)
                    self.assertLess(float((out - ref).abs().max()), 1e-4)


if __name__ == '__main__':
    unittest.main()
