'''
Decode optimisations: a fixed KV-cache window plus CUDA Graph token-by-token forwards.

Covered:
1. `KVLayerCache`'s fixed window (full-capacity view + additive mask) decodes token by token identically to the plain growing view;
2. `DecodeGraph` replay matches eager token-by-token decode (skipped when CUDA is unavailable).
'''
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from codon.block.attention import MultiHeadAttention
from codon.exp.block.hyper_lastest import HyperStack
from codon.exp import decode_graph as decode_graph_mod
from codon.exp.decode_graph import DecodeGraph, enable_static_kv_windows
from codon.model.cache import build_cache
from codon.model.sampler import Sampler
from codon.motif.motif_a1 import MotifA1

CUDA = torch.cuda.is_available()


def _stack(**kwargs):
    base = dict(
        num_blocks=2,
        dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_streams=2,
        num_kda=1,
        kda_head_k_dim=16,
        kda_expand_v=1.0,
        moe_top_k=2,
        moe_num_experts=4,
        moe_num_shared_experts=1,
        moe_use_aux_loss=True,
        moe_use_gate=True,
        moe_hidden_features=64,
        dropout=0.0,
    )
    base.update(kwargs)
    return HyperStack(**base)


class TestStaticKVWindow(unittest.TestCase):
    def test_static_window_matches_growing_decode(self):
        torch.manual_seed(0)
        attn = MultiHeadAttention(
            hidden_size=64, num_heads=4, num_kv_heads=2,
            is_causal=True, bias=False,
        ).eval()

        prompt = torch.randn(1, 3, 64)
        growing = build_cache(attn)
        static = build_cache(attn)
        with torch.no_grad():
            prefill_a = attn(hidden_states=prompt, past_key_value=growing).output
            prefill_b = attn(hidden_states=prompt, past_key_value=static).output
        self.assertLessEqual((prefill_a - prefill_b).abs().max().item(), 0.0)

        static.enable_static_window(capacity=16)
        self.assertTrue(static.is_static)
        self.assertEqual(static.k.shape[2], static.capacity, 'the fixed window should return the full capacity')

        steps = [torch.randn(1, 1, 64) for _ in range(4)]
        with torch.no_grad():
            for t, tok in enumerate(steps):
                a = attn(hidden_states=tok, past_key_value=growing, embedding_start=3 + t).output
                b = attn(hidden_states=tok, past_key_value=static, embedding_start=3 + t).output
                # The two paths use different KV lengths (4 vs 16) and SDPA may pick different backends,
                # so reduction-order differences reach 1e-5 even in fp32; compare relative error.
                scale = max(a.abs().max().item(), 1e-6)
                self.assertLessEqual((a - b).abs().max().item() / scale, 1e-5,
                                     f'step {t}')

    def test_static_window_overflow_raises(self):
        torch.manual_seed(0)
        attn = MultiHeadAttention(
            hidden_size=32, num_heads=2, num_kv_heads=2, bias=False,
        ).eval()
        cache = build_cache(attn)
        with torch.no_grad():
            attn(hidden_states=torch.randn(1, 1, 32), past_key_value=cache)
        cache.enable_static_window(capacity=cache.capacity)
        with self.assertRaises(RuntimeError):
            with torch.no_grad():
                for _ in range(cache.capacity + 1):
                    attn(hidden_states=torch.randn(1, 1, 32), past_key_value=cache)

    def test_mask_shields_invalid_positions(self):
        torch.manual_seed(0)
        attn = MultiHeadAttention(
            hidden_size=64, num_heads=4, num_kv_heads=4, bias=False,
        ).eval()
        cache = build_cache(attn)
        with torch.no_grad():
            attn(hidden_states=torch.randn(1, 2, 64), past_key_value=cache)
        cache.enable_static_window(capacity=8)
        mask = cache.attention_mask()
        self.assertEqual(tuple(mask.shape), (1, 1, 1, 8))
        self.assertTrue(torch.isfinite(mask[..., :2]).all())
        self.assertTrue(torch.isinf(mask[..., 2:]).all())


@unittest.skipUnless(CUDA, 'CUDA Graph requires CUDA')
class TestDecodeGraph(unittest.TestCase):
    def test_graph_replay_matches_eager(self):
        torch.manual_seed(0)
        dtype = torch.bfloat16
        model = _stack().to('cuda', dtype=dtype).eval()
        ref = copy.deepcopy(model)

        prompt = torch.randn(1, 4, 64, device='cuda', dtype=dtype)
        caches = model.alloc_cache()
        ref_caches = ref.alloc_cache()
        with torch.no_grad():
            _ = model(prompt, past_key_values=caches)
            ref(prompt, past_key_values=ref_caches)

        for block in caches:
            for cache in block:
                enabler = getattr(cache, 'enable_static_window', None)
                if enabler is not None:
                    enabler(capacity=4 + 4)

        graph = DecodeGraph(model, caches, warmup=1)
        for t in range(4):
            tok = torch.randn(1, 1, 64, device='cuda', dtype=dtype)
            with torch.no_grad():
                eager = ref(tok, past_key_values=ref_caches, embedding_start=4 + t).output
                got = graph.step(tok, start_pos=4 + t).output
            self.assertLessEqual(
                (got.float() - eager.float()).abs().max().item(), 2e-3, f'step {t}'
            )
        self.assertEqual(len(graph), 4, 'one graph per position')

    def test_graph_replay_with_int8_qat(self):
        '''int8 QAT layers (triton quantisation + int8 GEMM) must also be capturable.

        Dimensions must be large enough (`out_features >= 256` per layer) to really hit the int8 fast path.
        '''
        torch.manual_seed(0)
        dtype = torch.bfloat16
        cfg = dict(
            num_blocks=2, dim=256, num_heads=4, num_kv_heads=2, num_streams=2,
            num_kda=1, kda_head_k_dim=32, kda_expand_v=1.0, moe_top_k=2,
            moe_num_experts=4, moe_num_shared_experts=1, moe_use_aux_loss=True,
            moe_use_gate=True, moe_hidden_features=256, dropout=0.0, qat='ffn',
        )
        model = HyperStack(**cfg).to('cuda', dtype=dtype).eval()
        self.assertGreater(model.qat_summary()['int8_layers'], 0)
        ref = copy.deepcopy(model)

        prompt = torch.randn(1, 3, 256, device='cuda', dtype=dtype)
        caches = model.alloc_cache()
        ref_caches = ref.alloc_cache()
        with torch.no_grad():
            model(prompt, past_key_values=caches)
            ref(prompt, past_key_values=ref_caches)

        for block in caches:
            for cache in block:
                enabler = getattr(cache, 'enable_static_window', None)
                if enabler is not None:
                    enabler(capacity=8)

        graph = DecodeGraph(model, caches, warmup=1)
        for t in range(3):
            tok = torch.randn(1, 1, 256, device='cuda', dtype=dtype)
            with torch.no_grad():
                eager = ref(tok, past_key_values=ref_caches, embedding_start=3 + t).output
                got = graph.step(tok, start_pos=3 + t).output
            self.assertLessEqual(
                (got.float() - eager.float()).abs().max().item(), 5e-3, f'step {t}'
            )


class TestGenerateDecodeGraph(unittest.TestCase):
    def _model(self):
        torch.manual_seed(0)
        return MotifA1(
            vocab_size=32, model_dim=16, num_layers=1,
            num_heads=2, num_kv_heads=1, dropout=0.0,
        ).eval()

    def test_cpu_falls_back_to_eager(self):
        model = self._model()
        ids = torch.randint(0, 32, (1, 5))
        torch.manual_seed(1)
        eager = model.generate(ids, max_new_tokens=4, sampler=Sampler(temperature=1e-5))
        torch.manual_seed(1)
        with self.assertWarns(RuntimeWarning):
            got = model.generate(
                ids, max_new_tokens=4, sampler=Sampler(temperature=1e-5),
                use_decode_graph=True,
            )
        self.assertTrue(torch.equal(eager, got))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA Graph requires CUDA')
    def test_generate_uses_decode_graph_on_cuda(self):
        model = self._model().to('cuda')
        ids = torch.randint(0, 32, (1, 5), device='cuda')
        torch.manual_seed(1)
        eager = model.generate(ids, max_new_tokens=4, sampler=Sampler(temperature=1e-5))

        created = []
        orig = decode_graph_mod.build_decode_graph_for_model
        def spy(*args, **kwargs):
            graph = orig(*args, **kwargs)
            created.append(graph)
            return graph
        decode_graph_mod.build_decode_graph_for_model = spy
        try:
            torch.manual_seed(1)
            got = model.generate(
                ids, max_new_tokens=4, sampler=Sampler(temperature=1e-5),
                use_decode_graph=True,
            )
        finally:
            decode_graph_mod.build_decode_graph_for_model = orig
        self.assertTrue(torch.equal(eager, got))
        self.assertEqual(len(created), 1)
        self.assertIsNotNone(created[0])
        self.assertEqual(len(created[0]), 3, 'one graph per decode position')

    def test_enable_static_kv_windows_rejects_unknown_cache(self):
        class Plain:
            pass
        cache = build_cache(MultiHeadAttention(
            hidden_size=32, num_heads=2, num_kv_heads=2, bias=False,
        ).eval())
        self.assertFalse(enable_static_kv_windows([Plain(), cache], 8))
        self.assertFalse(cache.is_static, 'rejecting must not mutate caches')
        self.assertTrue(enable_static_kv_windows([cache], 8))
        self.assertTrue(cache.is_static)


if __name__ == '__main__':
    unittest.main(verbosity=2)
