import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import unittest
import torch
from codon.block.attention import MultiHeadAttention, MultiHeadAttentionLegacy
from codon.model.cache import (
    build_cache,
    KVLayerCache,
    TensorLayerCache,
    HCALayerCache,
    CSALayerCache
)


class TestMultiHeadAttention(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = 2
        self.seq_len = 64
        self.hidden_size = 512
        self.num_heads = 8
        self.num_kv_heads = 2  # GQA
        self.head_dim = self.hidden_size // self.num_heads
        
        self.x = torch.randn(self.batch_size, self.seq_len, self.hidden_size, device=self.device)

    def test_mutex_hca_csa_error(self):
        """Tests that HCA and CSA are mutually exclusive (legacy multi-mechanism class)."""
        with self.assertRaises(AssertionError):
            MultiHeadAttentionLegacy(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                use_hca=True,
                use_csa=True
            )

    def test_standard_gqa(self):
        """Tests standard GQA forward and cache updates."""
        model = MultiHeadAttention(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads
        ).to(self.device)

        cache = build_cache(model)
        self.assertIsInstance(cache, KVLayerCache)

        # 1. Prefill phase
        res1 = model(self.x, past_key_value=cache)
        self.assertEqual(res1.output.shape, (self.batch_size, self.seq_len, self.hidden_size))
        self.assertEqual(cache.seq_length, self.seq_len)

        # 2. Single decode step
        x_next = torch.randn(self.batch_size, 1, self.hidden_size, device=self.device)
        res2 = model(x_next, past_key_value=cache)
        self.assertEqual(res2.output.shape, (self.batch_size, 1, self.hidden_size))
        self.assertEqual(cache.seq_length, self.seq_len + 1)

    def test_mla_attention(self):
        """Tests the MLA mechanism with TensorLayerCache (legacy multi-mechanism class)."""
        model = MultiHeadAttentionLegacy(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            q_lora_rank=64,
            kv_lora_rank=32,
            rope_dim=16
        ).to(self.device)

        cache = build_cache(model)
        self.assertIsInstance(cache, TensorLayerCache)

        # Prefill
        res = model(self.x, past_key_value=cache)
        self.assertEqual(res.output.shape, (self.batch_size, self.seq_len, self.hidden_size))
        self.assertEqual(cache.seq_length, self.seq_len)

    def test_hca_attention(self):
        """Tests the HCA (FP4 / FP16) mechanism (legacy multi-mechanism class)."""
        for fp4_option in [True, False]:
            model = MultiHeadAttentionLegacy(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                use_hca=True,
                hca_latent_dim=64,
                hca_block_size=16,
                hca_fp4_storage=fp4_option
            ).to(self.device)

            cache = build_cache(model)
            self.assertIsInstance(cache, HCALayerCache)

            res = model(self.x, past_key_value=cache)
            self.assertEqual(res.output.shape, (self.batch_size, self.seq_len, self.hidden_size))
            
            # Block count check (64 / 16 = 4 blocks)
            expected_blocks = self.seq_len // 16
            self.assertEqual(cache.seq_length, expected_blocks)

    def test_csa_attention(self):
        """Tests the CSA mechanism and Top-K selection (legacy multi-mechanism class)."""
        model = MultiHeadAttentionLegacy(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            use_csa=True,
            csa_compressed_dim=64,
            csa_block_size=4,
            csa_top_k=8
        ).to(self.device)

        cache = build_cache(model)
        self.assertIsInstance(cache, CSALayerCache)

        res = model(self.x, past_key_value=cache)
        self.assertEqual(res.output.shape, (self.batch_size, self.seq_len, self.hidden_size))
        self.assertEqual(cache.seq_length, self.seq_len // 4)

    def test_backward_pass(self):
        """Tests training gradient backprop across all modes (Standard GQA uses plain MHA, the rest the legacy multi-mechanism class)."""
        configs = [
            {"name": "Standard GQA", "kwargs": {"num_kv_heads": 2}},
            {"name": "MLA", "kwargs": {"q_lora_rank": 64, "kv_lora_rank": 32, "rope_dim": 16}, "legacy": True},
            {"name": "HCA", "kwargs": {"use_hca": True, "hca_latent_dim": 64, "hca_block_size": 16}, "legacy": True},
            {"name": "CSA", "kwargs": {"use_csa": True, "csa_compressed_dim": 64, "csa_block_size": 4, "csa_top_k": 8}, "legacy": True}
        ]

        for config in configs:
            with self.subTest(mode=config["name"]):
                attn_cls = MultiHeadAttentionLegacy if config.get("legacy") else MultiHeadAttention
                model = attn_cls(
                    hidden_size=self.hidden_size,
                    num_heads=self.num_heads,
                    **config["kwargs"]
                ).to(self.device)
                
                x = torch.randn(self.batch_size, self.seq_len, self.hidden_size, device=self.device, requires_grad=True)
                out = model(x).output
                loss = out.sum()
                loss.backward()

                self.assertIsNotNone(x.grad, f"Gradient lost in {config['name']}")
                self.assertFalse(torch.isnan(x.grad).any(), f"NaN gradient detected in {config['name']}")


if __name__ == "__main__":
    unittest.main()