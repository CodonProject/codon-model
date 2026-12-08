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
from codon.exp.decode_graph import DecodeGraph
from codon.model.cache import build_cache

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


if __name__ == '__main__':
    unittest.main(verbosity=2)
