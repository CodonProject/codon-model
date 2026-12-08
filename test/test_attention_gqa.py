'''
Regression tests for the GQA / attention chain.

Covers two changes:
1. `codon/ops/attention.py::apply_attention`: causal no longer builds an [L, L] mask,
   the mask dtype follows the query (fixing the old failure that raised outright under bf16:
   `RuntimeError: expected scalar type Float but found BFloat16`),
   native GQA (`enable_gqa`) matches explicitly expanding the head count.
2. `codon/model/cache.py::KVLayerCache`: the pre-allocated, doubling-growth implementation is numerically identical to the old
   `torch.cat` version, with `seq_length` / `capacity` / `to()` / `reset()` semantics unchanged.
'''
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codon.block.attention.mha import MultiHeadAttention
from codon.model.cache import KVLayerCache, build_cache
from codon.ops.attention import apply_attention


def _reference_attention(q, k, v, causal=True, mask=None, group=None):
    '''fp64 reference: optional GQA expansion + bottom-right-aligned causal mask + optional padding mask.'''
    if group is not None and group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    tgt_len, src_len = q.shape[-2], k.shape[-2]
    scores = torch.matmul(q.double(), k.double().transpose(-2, -1)) / (q.shape[-1] ** 0.5)
    if causal:
        causal_mask = torch.tril(
            torch.ones((tgt_len, src_len), dtype=torch.bool), diagonal=src_len - tgt_len
        )
        scores = scores.masked_fill(~causal_mask, float('-inf'))
    if mask is not None:
        pad = mask.view(mask.shape[0], 1, 1, mask.shape[-1]).bool()
        scores = scores.masked_fill(~pad, float('-inf'))
    return torch.matmul(torch.softmax(scores, dim=-1), v.double())


class TestApplyAttentionSemantics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.b, self.hq, self.hk, self.d = 2, 4, 2, 16
        self.seq = 13
        self.q = torch.randn(self.b, self.hq, self.seq, self.d)
        self.k = torch.randn(self.b, self.hk, self.seq, self.d)
        self.v = torch.randn(self.b, self.hk, self.seq, self.d)

    def test_causal_matches_reference(self):
        out = apply_attention(self.q, self.k, self.v, is_causal=True).output
        ref = _reference_attention(self.q, self.k, self.v, causal=True, group=2)
        self.assertLess(float((out.double() - ref).abs().max()), 1e-5)

    def test_non_causal_matches_reference(self):
        out = apply_attention(self.q, self.k, self.v, is_causal=False).output
        ref = _reference_attention(self.q, self.k, self.v, causal=False, group=2)
        self.assertLess(float((out.double() - ref).abs().max()), 1e-5)

    def test_all_true_pad_mask_is_identity(self):
        mask = torch.ones(self.b, self.seq, dtype=torch.bool)
        plain = apply_attention(self.q, self.k, self.v, is_causal=True).output
        masked = apply_attention(self.q, self.k, self.v, attention_mask=mask, is_causal=True).output
        self.assertLess(float((plain - masked).abs().max()), 1e-6)

    def test_pad_mask_masks_keys(self):
        mask = torch.ones(self.b, self.seq, dtype=torch.bool)
        mask[:, self.seq - 4:] = False
        plain = apply_attention(self.q, self.k, self.v, is_causal=True).output
        masked = apply_attention(self.q, self.k, self.v, attention_mask=mask, is_causal=True).output
        ref = _reference_attention(self.q, self.k, self.v, causal=True, mask=mask, group=2)
        # Four usable keys for the last token are removed, so the output must change
        self.assertGreater(float((plain[:, :, -1] - masked[:, :, -1]).abs().max()), 1e-3)
        self.assertLess(float((masked.double() - ref).abs().max()), 1e-5)

    def test_additive_mask_is_not_rewritten(self):
        # An additive mask (containing -inf) must not be treated as a 0/1 mask and inverted again
        additive = torch.zeros(1, 1, 1, self.seq)
        additive[..., :2] = float('-inf')
        out = apply_attention(self.q, self.k, self.v, attention_mask=additive, is_causal=False).output
        keep = torch.ones(self.b, self.seq, dtype=torch.bool)
        keep[:, :2] = False  # -inf = mask the first two keys
        ref = _reference_attention(self.q, self.k, self.v, causal=False, mask=keep, group=2)
        self.assertLess(float((out.double() - ref).abs().max()), 1e-5)

    def test_decode_matches_last_prefill_token(self):
        full = apply_attention(self.q, self.k, self.v, is_causal=True).output
        last = apply_attention(self.q[:, :, -1:], self.k, self.v, is_causal=True).output
        self.assertLess(float((full[:, :, -1:] - last).abs().max()), 1e-5)

    def test_native_gqa_matches_expanded(self):
        expanded_k = self.k.repeat_interleave(2, dim=1)
        expanded_v = self.v.repeat_interleave(2, dim=1)
        native = apply_attention(self.q, self.k, self.v, is_causal=True, enable_gqa=True).output
        expanded = apply_attention(self.q, expanded_k, expanded_v, is_causal=True).output
        self.assertLess(float((native - expanded).abs().max()), 1e-5)

    def test_attention_weights_are_normalised_and_consistent(self):
        out = apply_attention(
            self.q, self.k, self.v, is_causal=True, output_attentions=True,
        )
        weights = out.attention_weights
        self.assertEqual(tuple(weights.shape), (self.b, self.hq, self.seq, self.seq))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)), atol=1e-5))
        # Strictly causal: the upper triangle must be 0
        upper = torch.triu(torch.ones(self.seq, self.seq, dtype=torch.bool), diagonal=1)
        self.assertEqual(float(weights[:, :, upper].abs().max()), 0.0)
        manual = torch.matmul(weights, self.v.repeat_interleave(2, dim=1))
        self.assertLess(float((out.output - manual).abs().max()), 1e-5)

    def test_bf16_does_not_raise(self):
        # The old implementation raised RuntimeError here (fp32 mask + bf16 input)
        q = self.q.bfloat16()
        k = self.k.bfloat16()
        v = self.v.bfloat16()
        out = apply_attention(q, k, v, is_causal=True).output
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all())

    def test_chunked_prefill_with_cache_alignment(self):
        # q_len > 1 with src_len > q_len: PyTorch's is_causal equals the bottom-right-aligned causal mask,
        # confirming here that our explicit-mask path keeps the same semantics.
        q = self.q[:, :, -4:]
        out = apply_attention(q, self.k, self.v, is_causal=True).output
        ref = _reference_attention(q, self.k, self.v, causal=True, group=2)
        self.assertLess(float((out.double() - ref).abs().max()), 1e-5)

    def test_batch_mask_broadcasts(self):
        # The old implementation added a [B, L] mask to a [1, 1, L, L] causal mask, which broke on shapes when B > 1
        mask = torch.ones(self.b, self.seq, dtype=torch.bool)
        mask[1, -3:] = False
        out = apply_attention(self.q, self.k, self.v, attention_mask=mask, is_causal=True).output
        self.assertTrue(torch.isfinite(out).all())


class TestKVLayerCache(unittest.TestCase):
    def _tensors(self, seq, b=2, h=4, d=8):
        k = torch.randn(b, h, seq, d)
        v = torch.randn(b, h, seq, d)
        return k, v

    def test_update_accumulates_like_cat(self):
        cache = KVLayerCache()
        pieces_k, pieces_v = [], []
        for length in (5, 3, 1, 7):
            k, v = self._tensors(length)
            pieces_k.append(k)
            pieces_v.append(v)
            cache.update(k, v)
        self.assertEqual(cache.seq_length, 16)
        self.assertGreaterEqual(cache.capacity, 16)
        expected_k = torch.cat(pieces_k, dim=2)
        expected_v = torch.cat(pieces_v, dim=2)
        self.assertLess(float((cache.k - expected_k).abs().max()), 1e-6)
        self.assertLess(float((cache.v - expected_v).abs().max()), 1e-6)
        self.assertEqual(tuple(cache.k.shape), (2, 4, 16, 8))

    def test_views_follow_logical_length(self):
        cache = KVLayerCache()
        k, v = self._tensors(4)
        cache.update(k, v)
        self.assertEqual(cache.k.shape[2], 4)
        cache.update(*self._tensors(2))
        self.assertEqual(cache.k.shape[2], 6)
        self.assertGreaterEqual(cache.capacity, 6)
        # Capacity beyond the logical view must never be read
        self.assertEqual(cache.k.shape[2], cache.seq_length)

    def test_capacity_grows_geometrically(self):
        cache = KVLayerCache()
        cache.update(*self._tensors(64))
        first = cache.capacity
        self.assertEqual(first, 64)  # allocated on demand, no over-allocation
        cache.update(*self._tensors(1))
        second = cache.capacity  # 64 -> 128 (doubling), not +1 per step
        self.assertEqual(second, 128)
        for _ in range(63):
            cache.update(*self._tensors(1))
        self.assertEqual(cache.seq_length, 128)
        self.assertEqual(cache.capacity, 128)  # exactly full, still no growth
        cache.update(*self._tensors(1))
        self.assertEqual(cache.capacity, 256)

    def test_reset_and_to(self):
        cache = KVLayerCache()
        cache.update(*self._tensors(6))
        cache.reset()
        self.assertEqual(cache.seq_length, 0)
        self.assertIsNone(cache.k)
        k, v = self._tensors(6)
        cache.update(k, v)
        cache.to(torch.float64)
        self.assertEqual(cache.k.dtype, torch.float64)
        self.assertLess(float((cache.k - k.double()).abs().max()), 1e-6)
        self.assertEqual(cache.seq_length, 6)

    def test_empty_update_is_noop(self):
        cache = KVLayerCache()
        cache.update(*self._tensors(0))
        self.assertEqual(cache.seq_length, 0)
        cache.update(*self._tensors(2))
        cache.update(*self._tensors(0))
        self.assertEqual(cache.seq_length, 2)


class TestMultiHeadAttentionGQA(unittest.TestCase):
    def _model(self, dtype=torch.float32):
        torch.manual_seed(1)
        model = MultiHeadAttention(
            hidden_size=128, num_heads=4, num_kv_heads=2,
            use_qk_norm=True, use_gate=True, bias=False, is_causal=True,
        ).to(dtype=dtype).eval()
        return model

    def test_bf16_forward(self):
        model = self._model(torch.bfloat16)
        x = torch.randn(2, 16, 128, dtype=torch.bfloat16)
        with torch.no_grad():
            out = model(x)
        self.assertEqual(out.output.shape, (2, 16, 128))
        self.assertEqual(out.output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out.output).all())

    def test_native_gqa_flag_matches_default(self):
        model = self._model()
        native = MultiHeadAttention(
            hidden_size=128, num_heads=4, num_kv_heads=2,
            use_qk_norm=True, use_gate=True, bias=False, is_causal=True,
            native_gqa=True,
        ).eval()
        native.load_state_dict(model.state_dict())
        x = torch.randn(2, 11, 128)
        with torch.no_grad():
            a = model(x).output
            b = native(x).output
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_cache_prefill_decode_consistency(self):
        model = self._model()
        x = torch.randn(2, 24, 128)
        with torch.no_grad():
            full = model(x).output
            cache = build_cache(model)
            self.assertIsInstance(cache, KVLayerCache)
            model(x[:, :-1], past_key_value=cache)
            last = model(x[:, -1:], past_key_value=cache).output
        self.assertLess(float((full[:, -1:] - last).abs().max()), 1e-5)
        self.assertEqual(cache.seq_length, 24)

    def test_cache_growth_stays_correct(self):
        model = self._model()
        x = torch.randn(2, 8, 128)
        with torch.no_grad():
            ref = model(x).output
            cache = build_cache(model)
            outs = [model(x[:, i:i + 1], past_key_value=cache).output for i in range(8)]
        stacked = torch.cat(outs, dim=1)
        self.assertLess(float((ref - stacked).abs().max()), 1e-4)
        self.assertEqual(cache.seq_length, 8)

    def test_attn_mask_two_dim(self):
        model = self._model()
        x = torch.randn(2, 12, 128)
        mask = torch.ones(2, 12, dtype=torch.bool)
        with torch.no_grad():
            plain = model(x).output
            masked = model(x, attention_mask=mask).output
        self.assertLess(float((plain - masked).abs().max()), 1e-5)


if __name__ == '__main__':
    unittest.main()
