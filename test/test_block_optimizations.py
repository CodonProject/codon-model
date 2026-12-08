'''
Block-level optimization regression tests.

Covers the two per-forward overheads removed during the ``block优化`` pass:

* ``codon/ops/engram.py`` – the ``[1, 1, num_tables]`` modulus tensor used to be
  rebuilt with ``torch.as_tensor(..., device='cuda')`` on every Engram forward,
  which is a blocking host->device copy that drains the GPU stream.
* ``codon/block/embedding.py`` – the RoPE prefill path (scalar ``start_pos`` with
  more than one token) re-computed ``arange + start`` and gathered/cast the
  cos/sin tables per layer per forward; both are now cached.

The behavioral contracts exercised here are deliberately narrow: same result,
no repeated host->device copy, bounded cache size.
'''

import unittest
from unittest import mock

import torch

from codon.block.embedding import RotaryEmbedding
from codon.ops import engram as engram_ops
from codon.ops.engram import _TABLE_SIZE_CACHE, _size_tensor, build_ngram_indices


class TestEngramSizeTensorCache(unittest.TestCase):
    def test_size_tensor_is_cached(self):
        _TABLE_SIZE_CACHE.clear()
        device = torch.device('cpu')

        first = _size_tensor((5, 7), device)
        second = _size_tensor((5, 7), device)

        self.assertIs(first, second)
        self.assertEqual(tuple(first.shape), (1, 1, 2))
        self.assertEqual(first.tolist(), [[[5, 7]]])

    def test_size_tensor_cache_is_bounded(self):
        _TABLE_SIZE_CACHE.clear()

        for i in range(20):
            _size_tensor((i + 1,), torch.device('cpu'))

        self.assertLessEqual(len(_TABLE_SIZE_CACHE), 8)

    def test_build_ngram_indices_reuses_size_tensor(self):
        _TABLE_SIZE_CACHE.clear()
        ids = torch.randint(1, 50, (2, 8))
        kwargs = dict(orders=(2, 3), num_heads=2, table_sizes=(53, 59, 61, 67))

        build_ngram_indices(ids, **kwargs)

        with mock.patch.object(
            engram_ops.torch, 'as_tensor', wraps=torch.as_tensor
        ) as spy:
            indices = build_ngram_indices(ids, **kwargs)

        self.assertEqual(spy.call_count, 0)
        self.assertEqual(tuple(indices.shape), (2, 8, 4))


class TestRotaryPrefillCache(unittest.TestCase):
    def _rope(self) -> RotaryEmbedding:
        torch.manual_seed(0)
        return RotaryEmbedding(model_dim=8, max_len=32)

    def test_prefill_cache_skips_recompute(self):
        rope = self._rope()
        x = torch.randn(2, 6, 8)

        first = rope(x, start_pos=0)
        # The first call populated the cache ...
        self.assertEqual(len(rope._cos_sin_cache), 1)

        with mock.patch(
            'codon.block.embedding.torch.arange', wraps=torch.arange
        ) as arange:
            second = rope(x, start_pos=0)

        # ... so the second call must not rebuild positions / regather cos, sin.
        self.assertEqual(arange.call_count, 0)
        self.assertTrue(torch.equal(first, second))

    def test_prefill_cache_matches_positions_path(self):
        rope = self._rope()
        x = torch.randn(1, 5, 8)

        cached = rope(x, start_pos=3)
        positions = torch.arange(3, 8).view(1, 5)
        reference = rope(x, positions=positions)

        self.assertTrue(torch.allclose(cached, reference, atol=1e-6))

    def test_decode_slice_matches_prefill_cache(self):
        rope = self._rope()
        x = torch.randn(1, 4, 8)

        prefill = rope(x, start_pos=0)
        step = rope(x[:, 2:3], start_pos=2)

        self.assertTrue(torch.allclose(prefill[:, 2:3], step, atol=1e-6))


if __name__ == '__main__':
    unittest.main()
