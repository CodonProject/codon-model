'''Chunk-wise causal (block-causal) attention tests.

Semantics: tokens are grouped into fixed chunks of ``chunk_size`` positions
aligned at index 0. A query always sees its own chunk and earlier chunks
(block-causal); ``is_causal=True`` additionally applies the usual token-level
causal mask inside each chunk. ``chunk_window_size`` limits the chunk distance
(0 = own chunk only), and ``sink_chunks`` keeps the first N chunks visible.
Queries are right-bottom aligned with keys when ``tgt_len != src_len``.
'''
import unittest

import torch

from codon.block.attention.mha import MultiHeadAttention
from codon.block.diffusion.dit import DiTBlock
from codon.impl.dit import DiT
from codon.model.cache import KVLayerCache
from codon.ops.attention import apply_attention, validate_chunk_attention_params

try:
    from codon.ops.attn_cuda import (
        HAS_TRITON_GQA,
        triton_gqa_decode,
        triton_gqa_forward,
    )
except Exception:  # pragma: no cover - optional CUDA dependency
    HAS_TRITON_GQA = False
    triton_gqa_decode = None
    triton_gqa_forward = None


def _chunk_reference(q, k, v, is_causal=False, window_size=None,
                     chunk_size=None, chunk_window_size=None, sink_chunks=0,
                     mask=None):
    '''fp64 reference attention with token window + chunk-wise causal mask.'''
    group = q.shape[1] // k.shape[1]
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    tgt_len, src_len = q.shape[-2], k.shape[-2]
    scores = torch.matmul(q.double(), k.double().transpose(-2, -1)) / (q.shape[-1] ** 0.5)
    device = scores.device
    q_pos = torch.arange(tgt_len, device=device).unsqueeze(1) + (src_len - tgt_len)
    k_pos = torch.arange(src_len, device=device).unsqueeze(0)
    keep = torch.ones((tgt_len, src_len), dtype=torch.bool, device=device)
    if is_causal:
        keep = keep & (k_pos <= q_pos)
    if window_size is not None:
        if is_causal:
            keep = keep & (k_pos >= q_pos - window_size)
        else:
            keep = keep & ((k_pos - q_pos).abs() <= window_size)
    if chunk_size is not None:
        q_chunk = q_pos // chunk_size
        k_chunk = k_pos // chunk_size
        keep = keep & (k_chunk <= q_chunk)
        if chunk_window_size is not None:
            recent = (q_chunk - k_chunk) <= chunk_window_size
            if sink_chunks:
                recent = recent | (k_chunk < sink_chunks)
            keep = keep & recent
    if mask is not None:
        pad = mask.view(mask.shape[0], 1, 1, mask.shape[-1]).bool()
        keep = keep & pad
    scores = scores.masked_fill(~keep, float('-inf'))
    return torch.matmul(torch.softmax(scores, dim=-1), v.double())


class TestChunkMaskValidation(unittest.TestCase):
    def test_valid_and_invalid_arguments(self):
        validate_chunk_attention_params(None, None, 0)
        validate_chunk_attention_params(4, None, 0)
        validate_chunk_attention_params(4, 0, 2)
        for kwargs in (
            dict(chunk_size=0),
            dict(chunk_size=-2),
            dict(chunk_size=True),
            dict(chunk_size=2.0),
            dict(chunk_size=4, chunk_window_size=-1),
            dict(chunk_size=None, chunk_window_size=1),
            dict(chunk_size=4, chunk_window_size=1, sink_chunks=-1),
            dict(chunk_size=None, sink_chunks=1),
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    validate_chunk_attention_params(**kwargs)


class TestApplyAttentionChunk(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.b, self.h, self.d = 2, 3, 16
        self.seq = 11
        self.q = torch.randn(self.b, self.h, self.seq, self.d)
        self.k = torch.randn(self.b, self.h, self.seq, self.d)
        self.v = torch.randn(self.b, self.h, self.seq, self.d)

    def _check(self, causal, chunk_size, chunk_window=None, sink=0,
               window=None, tgt_len=None, mask=None):
        tgt_len = tgt_len or self.seq
        q = self.q[:, :, :tgt_len]
        out = apply_attention(
            q, self.k, self.v, attention_mask=mask, is_causal=causal,
            window_size=window, chunk_size=chunk_size,
            chunk_window_size=chunk_window, sink_chunks=sink,
        ).output
        ref = _chunk_reference(
            q, self.k, self.v, is_causal=causal, window_size=window,
            chunk_size=chunk_size, chunk_window_size=chunk_window,
            sink_chunks=sink, mask=mask,
        )
        self.assertLess(float((out.double() - ref).abs().max()), 1e-5)

    def test_block_causal_and_token_causal(self):
        for causal in (True, False):
            for chunk in (1, 3, 4, 6, 11):
                with self.subTest(causal=causal, chunk=chunk):
                    self._check(causal, chunk)

    def test_chunk_window_and_sinks(self):
        for causal in (True, False):
            for chunk_window in (0, 1, 2, 5):
                for sink in (0, 1, 2):
                    with self.subTest(causal=causal, cw=chunk_window, sink=sink):
                        self._check(causal, 4, chunk_window=chunk_window, sink=sink)

    def test_token_window_combined_with_chunk_window(self):
        for causal in (True, False):
            for window, chunk_window, sink in ((5, 1, 0), (5, 1, 1), (2, 2, 2)):
                with self.subTest(causal=causal, window=window, cw=chunk_window, sink=sink):
                    self._check(causal, 4, chunk_window=chunk_window, sink=sink, window=window)

    def test_chunk_size_covering_sequence_is_noop(self):
        for causal in (True, False):
            for chunk in (self.seq, self.seq + 5):
                with self.subTest(causal=causal, chunk=chunk):
                    plain = apply_attention(self.q, self.k, self.v, is_causal=causal).output
                    out = apply_attention(
                        self.q, self.k, self.v, is_causal=causal, chunk_size=chunk,
                        chunk_window_size=0, sink_chunks=1,
                    ).output
                    self.assertLess(float((out - plain).abs().max()), 1e-6)

    def test_chunked_prefill_right_bottom_alignment(self):
        # Queries correspond to the last tgt_len positions, so the first query
        # can already be in a later chunk than index 0.
        for causal in (True, False):
            for tgt_len in (1, 3, 5, 7):
                with self.subTest(causal=causal, tgt_len=tgt_len):
                    self._check(causal, 4, chunk_window=1, sink=1, tgt_len=tgt_len)

    def test_chunk_mask_combines_with_padding_mask(self):
        mask = torch.ones(self.b, self.seq, dtype=torch.bool)
        mask[:, -3:] = False
        for causal in (True, False):
            with self.subTest(causal=causal):
                self._check(causal, 4, chunk_window=1, sink=1, mask=mask)

    def test_attention_weights_with_chunk_mask(self):
        out = apply_attention(
            self.q, self.k, self.v, is_causal=True, chunk_size=4,
            chunk_window_size=1, sink_chunks=1, output_attentions=True,
        )
        self.assertEqual(tuple(out.attention_weights.shape), (self.b, self.h, self.seq, self.seq))
        self.assertLess(float((out.attention_weights.sum(-1) - 1).abs().max()), 1e-5)
        # Keys outside the window carry zero attention weight.
        w = out.attention_weights
        self.assertEqual(float(w[..., 0, 10].abs().max()), 0.0)


class TestChunkMultiHeadAttention(unittest.TestCase):
    def _make(self, **kwargs):
        torch.manual_seed(7)
        return MultiHeadAttention(
            hidden_size=32, num_heads=4, use_qk_norm=False, dropout=0.0,
            is_causal=True, **kwargs,
        )

    def test_mha_matches_projected_attention(self):
        m = self._make(chunk_size=4, chunk_window_size=1, sink_chunks=1)
        x = torch.randn(2, 10, 32)
        out = m(x).output
        b, t, _ = x.shape
        q = m.q_proj(x).view(b, t, 4, 8).transpose(1, 2)
        k = m.k_proj(x).view(b, t, 4, 8).transpose(1, 2)
        v = m.v_proj(x).view(b, t, 4, 8).transpose(1, 2)
        attn = apply_attention(
            q, k, v, is_causal=True, chunk_size=4, chunk_window_size=1, sink_chunks=1,
        ).output
        ref = m.o_proj(attn.transpose(1, 2).reshape(b, t, 32))
        self.assertLess(float((out - ref).abs().detach().max()), 1e-5)

    def test_streaming_matches_full_sequence(self):
        for chunk_window, sink in ((None, 0), (1, 0), (1, 1), (0, 2)):
            with self.subTest(cw=chunk_window, sink=sink):
                m = self._make(
                    chunk_size=4, chunk_window_size=chunk_window, sink_chunks=sink,
                )
                x = torch.randn(2, 11, 32)
                full = m(x).output
                cache = KVLayerCache()
                outs = [m(x[:, t:t + 1], past_key_value=cache).output for t in range(11)]
                stream = torch.cat(outs, dim=1)
                self.assertLess(float((stream - full).abs().detach().max()), 1e-5)

    def test_cross_attention_rejects_chunking(self):
        m = self._make(chunk_size=4)
        x = torch.randn(2, 6, 32)
        kv = torch.randn(2, 5, 32)
        with self.assertRaises(ValueError):
            m(x, kv_states=kv)

    def test_static_cache_decode_matches_full_sequence(self):
        m = self._make(chunk_size=4, chunk_window_size=1, sink_chunks=1)
        x = torch.randn(1, 14, 32)
        full = m(x).output
        cache = KVLayerCache()
        cache.enable_static_window(capacity=32)
        for i in range(14):
            cache.set_length(i)
            step = m(x[:, i:i + 1], past_key_value=cache).output
            self.assertLess(float((step - full[:, i:i + 1]).abs().detach().max()), 1e-5)


class TestChunkCacheTrimming(unittest.TestCase):
    def test_trim_to_chunk_window_blocks(self):
        cache = KVLayerCache()
        b, h, d = 1, 2, 8
        # Initially 1 head per batch; use an explicit tensor cache layout via
        # update with growing capacity after the first call.
        k0 = torch.randn(b, h, 8, d)
        v0 = torch.randn(b, h, 8, d)
        cache.update(k0, v0, dim=2, chunk_size=8, chunk_window_size=1, sink_chunks=0)
        self.assertEqual(cache.seq_length, 8)
        self.assertEqual(cache.retained_length, 8)
        for _ in range(3):
            k = torch.randn(b, h, 8, d)
            v = torch.randn(b, h, 8, d)
            cache.update(k, v, dim=2, chunk_size=8, chunk_window_size=1, sink_chunks=0)
        self.assertEqual(cache.seq_length, 32)
        self.assertEqual(cache.retained_length, 16)

    def test_sink_chunks_protects_full_history(self):
        cache = KVLayerCache()
        b, h, d = 1, 2, 8
        k0 = torch.randn(b, h, 8, d)
        v0 = torch.randn(b, h, 8, d)
        cache.update(k0, v0, dim=2, chunk_size=8, chunk_window_size=1, sink_chunks=1)
        for _ in range(2):
            cache.update(
                torch.randn(b, h, 8, d), torch.randn(b, h, 8, d), dim=2,
                chunk_size=8, chunk_window_size=1, sink_chunks=1,
            )
        self.assertEqual(cache.seq_length, 24)
        self.assertEqual(cache.retained_length, 24)


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_TRITON_GQA,
    'CUDA + Triton required',
)
class TestTritonChunkAttention(unittest.TestCase):
    TOL = {torch.float32: 1e-4, torch.float16: 4e-3, torch.bfloat16: 3e-2}

    def _check_forward(self, dtype, causal, chunk_window, sink, chunk_size=4,
                       window=None, lq=10, lkv=14, b=2, hq=4, hkv=2, d=32):
        torch.manual_seed(17)
        q = torch.randn(b, hq, lq, d, device='cuda', dtype=dtype)
        k = torch.randn(b, hkv, lkv, d, device='cuda', dtype=dtype)
        v = torch.randn(b, hkv, lkv, d, device='cuda', dtype=dtype)
        out = triton_gqa_forward(
            q, k, v, is_causal=causal, window_size=window,
            chunk_size=chunk_size, chunk_window_size=chunk_window,
            sink_chunks=sink,
        )
        ref = _chunk_reference(
            q, k, v, is_causal=causal, window_size=window, chunk_size=chunk_size,
            chunk_window_size=chunk_window, sink_chunks=sink,
        )
        self.assertEqual(out.shape, q.shape)
        self.assertLess(
            float((out.double() - ref).abs().max()), self.TOL[dtype],
            msg=f'dtype={dtype} causal={causal} cw={chunk_window} sink={sink} '
                f'window={window} chunk={chunk_size} lq={lq} lkv={lkv}',
        )

    def _check_decode(self, dtype, chunk_size, chunk_window, sink,
                      window=None, lkv=130, b=1, hq=4, hkv=2, d=64):
        torch.manual_seed(19)
        q = torch.randn(b, hq, 1, d, device='cuda', dtype=dtype)
        k = torch.randn(b, hkv, lkv, d, device='cuda', dtype=dtype)
        v = torch.randn(b, hkv, lkv, d, device='cuda', dtype=dtype)
        out = triton_gqa_decode(
            q, k, v, is_causal=True, window_size=window,
            chunk_size=chunk_size, chunk_window_size=chunk_window,
            sink_chunks=sink,
        )
        ref = _chunk_reference(
            q, k, v, is_causal=True, window_size=window, chunk_size=chunk_size,
            chunk_window_size=chunk_window, sink_chunks=sink,
        )
        self.assertEqual(out.shape, q.shape)
        self.assertLess(
            float((out.double() - ref).abs().max()), self.TOL[dtype],
            msg=f'decode dtype={dtype} chunk={chunk_size} cw={chunk_window} '
                f'sink={sink} window={window} lkv={lkv}',
        )

    def test_forward_chunk_window_and_sinks(self):
        for causal in (True, False):
            for cw, sink in ((None, 0), (0, 0), (1, 0), (1, 1), (2, 2)):
                with self.subTest(causal=causal, cw=cw, sink=sink):
                    self._check_forward(torch.float32, causal, cw, sink)

    def test_forward_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._check_forward(dtype, True, 1, 1)

    def test_forward_token_and_chunk_window(self):
        for causal in (True, False):
            with self.subTest(causal=causal):
                self._check_forward(torch.float32, causal, 1, 1, window=6)

    def test_forward_chunked_prefill_alignment(self):
        for causal in (True, False):
            with self.subTest(causal=causal):
                self._check_forward(
                    torch.float32, causal, 1, 1, chunk_size=4, lq=5, lkv=13,
                )

    def test_decode_chunk_window_and_sinks(self):
        for cw in (0, 1, 2):
            for sink in (0, 1):
                with self.subTest(cw=cw, sink=sink):
                    self._check_decode(torch.float32, 16, cw, sink)

    def test_decode_token_window_with_chunk_window(self):
        for window, cw, sink in ((70, 1, 0), (70, 1, 1), (30, 2, 1)):
            with self.subTest(window=window, cw=cw, sink=sink):
                self._check_decode(torch.float32, 16, cw, sink, window=window)

    def test_decode_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._check_decode(dtype, 16, 1, 0)

    def test_decode_split_path_with_chunk_window(self):
        # Forces flash-decoding split across program ids while skipping old
        # chunks; wraps through the split and combine kernels.
        self._check_decode(torch.float32, 64, 10, 0, lkv=1500)
        self._check_decode(torch.float32, 64, 2, 1, lkv=600)

    def test_decode_chunk_size_covering_kv_is_noop(self):
        torch.manual_seed(21)
        lkv, b, hq, hkv, d = 130, 1, 4, 2, 64
        q = torch.randn(b, hq, 1, d, device='cuda')
        k = torch.randn(b, hkv, lkv, d, device='cuda')
        v = torch.randn(b, hkv, lkv, d, device='cuda')
        plain = triton_gqa_decode(q, k, v, is_causal=True)
        out = triton_gqa_decode(
            q, k, v, is_causal=True, chunk_size=lkv, chunk_window_size=0,
            sink_chunks=1,
        )
        self.assertLess(float((out - plain).abs().max()), 1e-5)


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_TRITON_GQA,
    'CUDA + Triton required',
)
class TestChunkMultiHeadAttentionTriton(unittest.TestCase):
    def test_triton_and_torch_paths_agree(self):
        torch.manual_seed(23)
        kwargs = dict(
            hidden_size=64, num_heads=4, num_kv_heads=2, use_qk_norm=False,
            dropout=0.0, is_causal=True, chunk_size=4, chunk_window_size=1,
            sink_chunks=1,
        )
        m_ref = MultiHeadAttention(**kwargs, use_triton=False).cuda()
        m_tri = MultiHeadAttention(**kwargs, use_triton=True).cuda()
        m_tri.load_state_dict(m_ref.state_dict())
        x = torch.randn(2, 10, 64, device='cuda')
        x1 = torch.randn(2, 1, 64, device='cuda')
        out_ref = m_ref(x).output
        out_tri = m_tri(x).output
        self.assertLess(float((out_ref - out_tri).abs().detach().max()), 2e-4)
        cache_ref, cache_tri = KVLayerCache(), KVLayerCache()
        dec_ref = m_ref(x1, past_key_value=cache_ref).output
        dec_tri = m_tri(x1, past_key_value=cache_tri).output
        self.assertLess(float((dec_ref - dec_tri).abs().detach().max()), 2e-4)
        self.assertEqual(cache_tri.seq_length, 1)
        self.assertEqual(cache_tri.retained_length, 1)


class TestChunkDiTIntegration(unittest.TestCase):
    def test_dit_block_and_model_forward_chunk_params(self):
        torch.manual_seed(29)
        block = DiTBlock(
            model_dim=32, num_heads=4, chunk_size=4, chunk_window_size=1,
            sink_chunks=1,
        )
        self.assertEqual(block.attn.chunk_size, 4)
        self.assertEqual(block.attn.chunk_window_size, 1)
        self.assertEqual(block.attn.sink_chunks, 1)
        x = torch.randn(2, 16, 32)
        out = block(x, cond=torch.randn(2, 32))
        self.assertEqual(tuple(out.shape), (2, 16, 32))

        model = DiT(
            hidden_size=32, depth=2, num_heads=4, in_channels=1, out_channels=1,
            input_dim=1, patch_size=2, chunk_size=4, chunk_window_size=1,
            sink_chunks=1,
        )
        self.assertEqual(model.blocks[0].attn.chunk_size, 4)
        self.assertEqual(model.blocks[1].attn.chunk_window_size, 1)
        self.assertEqual(model.blocks[0].attn.sink_chunks, 1)
        audio = torch.randn(2, 1, 6)
        out = model(audio, t=torch.tensor([0.5, 0.7]))
        self.assertEqual(tuple(out.shape), (2, 1, 6))

    def test_dit_rejects_invalid_chunk_args(self):
        with self.assertRaises(ValueError):
            DiT(
                hidden_size=32, depth=1, num_heads=4, in_channels=1,
                input_dim=1, patch_size=2, chunk_window_size=1,
            )
        with self.assertRaises(ValueError):
            DiT(
                hidden_size=32, depth=1, num_heads=4, in_channels=1,
                input_dim=1, patch_size=2, chunk_size=0,
            )


if __name__ == '__main__':
    unittest.main()
