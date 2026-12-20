"""Cross-operator compatibility tests for the Triton attention kernels and fallbacks.

Covers:
- GQA / HCA / CSA / MLA Triton kernels against PyTorch reference (causal + non-causal, dtypes)
- GQA constraint rejection (head_dim, head divisibility, autograd)
- torch.export compatibility of scan / chunk GDN / chunk KDA / MHA(use_triton=True)
- block-level Triton integration (accuracy and autograd guard)
- fp64 chunk operator preservation
"""
import math
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.ops.attn_cuda import (
    HAS_TRITON_GQA as HAS_TRITON,
    triton_csa_forward,
    triton_gqa_forward,
    triton_hca_forward,
    triton_mla_forward,
)
from codon.ops.attn_cuda.gdn import chunk_gated_delta_rule
from codon.ops.attn_cuda.kda import chunk_kimi_delta_rule
from codon.ops.scan import linear_recurrence_scan, parallel_scan

HAS_CUDA_TRITON = HAS_TRITON and torch.cuda.is_available()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _gqa_reference(q, k, v, is_causal):
    hq, hkv = q.shape[1], k.shape[1]
    k2 = k.repeat_interleave(hq // hkv, dim=1)
    v2 = v.repeat_interleave(hq // hkv, dim=1)
    q_len, kv_len = q.shape[2], k.shape[2]
    if is_causal and q_len != kv_len:
        mask = torch.tril(
            torch.ones(q_len, kv_len, device=q.device, dtype=torch.bool),
            diagonal=kv_len - q_len,
        )
        return F.scaled_dot_product_attention(q, k2, v2, attn_mask=mask)
    return F.scaled_dot_product_attention(q, k2, v2, is_causal=is_causal and q_len > 1)


def _maxdiff(a, b):
    return (a.float() - b.float()).abs().max().item()


def _tolerances(dtype):
    return 1e-3 if dtype == torch.float32 else 2e-2


@unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
class TestTritonAttentionKernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_gqa_matches_sdpa(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            q = torch.randn(2, 4, 37, 64, device=DEVICE, dtype=dtype)
            k = torch.randn(2, 2, 45, 64, device=DEVICE, dtype=dtype)
            v = torch.randn(2, 2, 45, 64, device=DEVICE, dtype=dtype)
            for is_causal in (False, True):
                with self.subTest(dtype=dtype, is_causal=is_causal):
                    out = triton_gqa_forward(q, k, v, is_causal=is_causal)
                    ref = _gqa_reference(q, k, v, is_causal)
                    self.assertEqual(out.shape, q.shape)
                    self.assertEqual(out.dtype, dtype)
                    self.assertLess(_maxdiff(out, ref), _tolerances(dtype))

    def test_gqa_rejects_unsupported(self):
        q = torch.randn(1, 2, 8, 64, device=DEVICE)
        k = torch.randn(1, 2, 8, 64, device=DEVICE)
        v = torch.randn(1, 2, 8, 64, device=DEVICE)
        for bad_d in (8, 24, 96):
            with self.subTest(bad_d=bad_d), self.assertRaises(ValueError):
                triton_gqa_forward(
                    torch.randn(1, 2, 8, bad_d, device=DEVICE),
                    torch.randn(1, 2, 8, bad_d, device=DEVICE),
                    torch.randn(1, 2, 8, bad_d, device=DEVICE),
                )
        with self.assertRaises(ValueError):
            triton_gqa_forward(
                q,
                torch.randn(1, 3, 8, 64, device=DEVICE),
                torch.randn(1, 3, 8, 64, device=DEVICE),
            )
        with self.assertRaises(RuntimeError):
            triton_gqa_forward(q.requires_grad_(True), k, v)

    def test_hca_csa_match_reference(self):
        for dtype in (torch.float32, torch.bfloat16):
            tol = _tolerances(dtype)
            B, H, Lq, D, Lat, Nb = 1, 2, 19, 64, 32, 11
            q = torch.randn(B, H, Lq, D, device=DEVICE, dtype=dtype)
            merged = torch.randn(B, Nb, Lat, device=DEVICE, dtype=dtype)
            w_k = torch.randn(Lat, H * D, device=DEVICE, dtype=dtype)
            w_v = torch.randn(Lat, H * D, device=DEVICE, dtype=dtype)
            ref_k = (merged @ w_k).view(B, Nb, H, D).transpose(1, 2)
            ref_v = (merged @ w_v).view(B, Nb, H, D).transpose(1, 2)
            ref = F.scaled_dot_product_attention(q, ref_k, ref_v)
            out = triton_hca_forward(q, merged, w_k, w_v)
            self.assertLess(_maxdiff(out, ref), tol, 'HCA %s' % dtype)

            B, H, Lq, D, Comp, TopK = 1, 2, 19, 64, 32, 13
            q = torch.randn(B, H, Lq, D, device=DEVICE, dtype=dtype)
            skv = torch.randn(B, TopK, Comp, device=DEVICE, dtype=dtype)
            w_k = torch.randn(Comp, H * D, device=DEVICE, dtype=dtype)
            w_v = torch.randn(Comp, H * D, device=DEVICE, dtype=dtype)
            ref_k = (skv @ w_k).view(B, TopK, H, D).transpose(1, 2)
            ref_v = (skv @ w_v).view(B, TopK, H, D).transpose(1, 2)
            ref = F.scaled_dot_product_attention(q, ref_k, ref_v)
            out = triton_csa_forward(q, skv, w_k, w_v)
            self.assertLess(_maxdiff(out, ref), tol, 'CSA %s' % dtype)

    def test_mla_matches_reference(self):
        for dtype in (torch.float32, torch.bfloat16):
            tol = _tolerances(dtype)
            B, H, Lq, Lkv, Dc, Dp, R = 1, 2, 19, 27, 32, 32, 32
            D = Dc + Dp
            qc = torch.randn(B, H, Lq, Dc, device=DEVICE, dtype=dtype)
            qp = torch.randn(B, H, Lq, Dp, device=DEVICE, dtype=dtype)
            kv = torch.randn(B, Lkv, R, device=DEVICE, dtype=dtype)
            kp = torch.randn(B, H, Lkv, Dp, device=DEVICE, dtype=dtype)
            w_kc = torch.randn(H, Dc, R, device=DEVICE, dtype=dtype) * 0.2
            w_vc = torch.randn(H, D, R, device=DEVICE, dtype=dtype) * 0.2
            k_c = torch.einsum('bkr,hdr->bhkd', kv, w_kc)
            v = torch.einsum('bkr,hdr->bhkd', kv, w_vc)
            scores = (qc @ k_c.transpose(-1, -2) + qp @ kp.transpose(-1, -2)) / math.sqrt(D)
            for is_causal in (False, True):
                with self.subTest(dtype=dtype, is_causal=is_causal):
                    if is_causal:
                        cm = torch.tril(
                            torch.ones(Lq, Lkv, device=DEVICE, dtype=torch.bool),
                            diagonal=Lkv - Lq,
                        )
                        attn = torch.softmax(scores.masked_fill(~cm, float('-inf')), dim=-1)
                    else:
                        attn = torch.softmax(scores, dim=-1)
                    ref = attn @ v
                    out = triton_mla_forward(
                        qc, qp, kv, kp, w_kc, w_vc, is_causal=is_causal
                    )
                    self.assertEqual(out.shape, (B, H, Lq, D))
                    self.assertLess(_maxdiff(out, ref), tol)


@unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
class TestExportCompatibility(unittest.TestCase):
    def test_export_scan_chunk_and_mha(self):
        from codon.block.attention.mha import MultiHeadAttention

        class ScanMod(nn.Module):
            def forward(self, a, b, s0, A, B):
                return parallel_scan(a, b, s0), linear_recurrence_scan(A, B)

        a = torch.randn(2, 16, 8, device=DEVICE)
        b = torch.randn(2, 16, 8, device=DEVICE)
        s0 = torch.randn(2, 8, device=DEVICE)
        A = torch.randn(2, 4, 8, 8, device=DEVICE) * 0.3
        B = torch.randn(2, 4, 8, 8, device=DEVICE) * 0.3
        ep = torch.export.export(ScanMod(), (a, b, s0, A, B))
        out_a, out_b = ep.module()(a, b, s0, A, B)
        self.assertEqual(tuple(out_a.shape), (2, 16, 8))
        self.assertEqual(tuple(out_b[0].shape), (2, 4, 8, 8))

        class ChunkMod(nn.Module):
            def forward(self, q, k, v, beta, g):
                return chunk_gated_delta_rule(q, k, v, beta, g, chunk_size=16)

        class KdaMod(nn.Module):
            def forward(self, q, k, v, beta, g):
                return chunk_kimi_delta_rule(q, k, v, beta, g, chunk_size=16)

        B, H, L, Dk, Dv = 1, 2, 32, 16, 16
        q = torch.randn(B, H, L, Dk, device=DEVICE)
        k = torch.randn(B, H, L, Dk, device=DEVICE)
        v = torch.randn(B, H, L, Dv, device=DEVICE)
        beta = torch.rand(B, H, L, device=DEVICE)
        g_gdn = -torch.rand(B, H, L, device=DEVICE)
        g_kda = -torch.rand(B, H, L, Dk, device=DEVICE)
        for name, mod, args in (
            ('gdn', ChunkMod(), (q, k, v, beta, g_gdn)),
            ('kda', KdaMod(), (q, k, v, beta, g_kda)),
        ):
            with self.subTest(name=name):
                ep = torch.export.export(mod, args)
                o, s = ep.module()(*args)
                self.assertEqual(tuple(o.shape), (B, H, L, Dv))
                self.assertEqual(tuple(s.shape), (B, H, Dk, Dv))

        class MhaMod(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = MultiHeadAttention(
                    64, 2, num_kv_heads=2, use_qk_norm=False, use_triton=True
                )

            def forward(self, x):
                return self.attn(x).output

        m = MhaMod().eval().to(DEVICE)
        x = torch.randn(1, 32, 64, device=DEVICE)
        ep = torch.export.export(m, (x,))
        self.assertEqual(tuple(ep.module()(x).shape), (1, 32, 64))


@unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
class TestBlockTritonIntegration(unittest.TestCase):
    def test_mha_triton_matches_torch_path(self):
        from codon.block.attention.mha import MultiHeadAttention

        torch.manual_seed(0)
        m_torch = MultiHeadAttention(
            64, 4, num_kv_heads=2, use_qk_norm=True, dropout=0.0, is_causal=True,
            use_triton=False,
        ).to(DEVICE).eval()
        m_triton = MultiHeadAttention(
            64, 4, num_kv_heads=2, use_qk_norm=True, dropout=0.0, is_causal=True,
            use_triton=True,
        ).to(DEVICE).eval()
        m_triton.load_state_dict(m_torch.state_dict())
        x = torch.randn(2, 32, 64, device=DEVICE)
        with torch.no_grad():
            ref = m_torch(x).output
            out = m_triton(x).output
        self.assertLess(_maxdiff(out, ref), 1e-3)

        # Non-causal equivalence
        m_torch.is_causal = False
        m_triton.is_causal = False
        with torch.no_grad():
            ref = m_torch(x).output
            out = m_triton(x).output
        self.assertLess(_maxdiff(out, ref), 1e-3)

    def test_mha_triton_training_grad(self):
        from codon.block.attention.mha import MultiHeadAttention

        m = MultiHeadAttention(
            64, 2, num_kv_heads=2, use_qk_norm=False, dropout=0.1, is_causal=True,
            use_triton=True,
        ).to(DEVICE).train()
        x = torch.randn(1, 16, 64, device=DEVICE, requires_grad=True)
        out = m(x).output
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertIsNotNone(m.q_proj.weight.grad)


class TestBlockCompatibility(unittest.TestCase):
    """Block-level contract fixes from the compatibility audit."""

    def test_attention_output_pytree_roundtrip(self):
        import torch.utils._pytree as pytree
        from codon.block.attention import AttentionOutput

        t = torch.zeros(2, 3)
        out = AttentionOutput(output=t, past_key_value=(t, t))
        flat, spec = pytree.tree_flatten(out)
        restored = pytree.tree_unflatten(flat, spec)
        self.assertIsInstance(restored, AttentionOutput)
        self.assertIs(restored.output, t)
        self.assertEqual(len(restored.past_key_value), 2)
        self.assertIs(restored.past_key_value[0], t)

    def test_cache_contracts(self):
        from codon.block.attention import (
            AttentionOutput,
            MultiHeadAttention,
            MultiHeadAttentionKEV,
        )
        from codon.model.cache import KVLayerCache, TensorLayerCache

        x = torch.randn(1, 4, 64, device=DEVICE)
        mha = MultiHeadAttention(
            64, 2, num_kv_heads=2, use_qk_norm=False, dropout=0.0, is_causal=True
        ).to(DEVICE).eval()
        with self.assertRaises(TypeError):
            mha(x, past_key_value=TensorLayerCache(concat_dim=2))
        kv = KVLayerCache()
        with torch.no_grad():
            out = mha(x, past_key_value=kv)
        self.assertIsInstance(out, AttentionOutput)
        self.assertIs(out.past_key_value, kv)
        self.assertEqual(kv.seq_length, 4)

        kev = MultiHeadAttentionKEV(
            64, 2, num_kv_heads=2, use_qk_norm=False, use_gate=False, dropout=0.0,
            is_causal=True,
        ).to(DEVICE).eval()
        with self.assertRaises(TypeError):
            kev(x, optimize_kv_cache=True, past_key_value=KVLayerCache())
        with self.assertRaises(TypeError):
            kev(x, optimize_kv_cache=False, past_key_value=TensorLayerCache(concat_dim=2))
        tc = TensorLayerCache(concat_dim=2)
        with torch.no_grad():
            out = kev(x, optimize_kv_cache=True, past_key_value=tc)
        self.assertIs(out.past_key_value, tc)
        self.assertEqual(tc.seq_length, 4)

    def test_kev_legacy_raw_cache(self):
        from codon.block.attention import MultiHeadAttentionKEV

        torch.manual_seed(0)
        kev = MultiHeadAttentionKEV(
            64, 2, num_kv_heads=2, use_qk_norm=False, use_gate=False, dropout=0.0,
            is_causal=False,
        ).to(DEVICE).eval()
        x_pre = torch.randn(2, 4, 64, device=DEVICE)
        x_gen = torch.randn(2, 1, 64, device=DEVICE)
        x_all = torch.cat((x_pre, x_gen), dim=1)
        with torch.no_grad():
            full = kev(x_all).output
            for optimize in (True, False):
                with self.subTest(optimize=optimize):
                    pre = kev(x_pre, use_cache=True, optimize_kv_cache=optimize)
                    gen = kev(
                        x_gen, past_key_value=pre.past_key_value, use_cache=True,
                        optimize_kv_cache=optimize, embedding_start=4,
                    )
                    self.assertEqual(tuple(gen.output.shape), (2, 1, 64))
                    self.assertLess(_maxdiff(gen.output, full[:, 4:]), 1e-4)

            # Legacy contract: a raw past_key_value is ignored without use_cache=True.
            pre_cache = kev(x_pre, use_cache=True).past_key_value
            fresh = kev(x_gen).output
            ignored = kev(x_gen, past_key_value=pre_cache).output
            self.assertLess(_maxdiff(ignored, fresh), 1e-7)

    def test_block_fp64_dispatch(self):
        import codon.block.attention.gdn as gdn_mod
        import codon.block.attention.kda as kda_mod
        from codon.block.attention import GatedDeltaAttention, KimiDeltaAttention
        from unittest import mock

        torch.manual_seed(0)
        x = torch.randn(1, 32, 64, dtype=torch.float64, device=DEVICE)
        cases = (
            ('gdn', gdn_mod, 'chunk_gated_delta_rule',
             GatedDeltaAttention(64, 2, head_k_dim=16, expand_v=1.0, chunk_size=16, dropout=0.0)),
            ('kda', kda_mod, 'chunk_kimi_delta_rule',
             KimiDeltaAttention(64, 2, head_k_dim=16, expand_v=1.0, chunk_size=16, dropout=0.0)),
        )
        for name, mod, attr, block in cases:
            with self.subTest(name=name):
                block = block.to(DEVICE).double().eval()
                seen = []
                orig = getattr(mod, attr)

                def spy(*args, _orig=orig, _seen=seen, **kwargs):
                    _seen.append(args[0].dtype)
                    return _orig(*args, **kwargs)

                with mock.patch.object(mod, attr, spy):
                    with torch.no_grad():
                        out = block(x).output
                self.assertEqual(out.dtype, torch.float64)
                self.assertTrue(seen and all(t == torch.float64 for t in seen), seen)

    def test_transformer_decoder_forwards_use_triton(self):
        from codon.block.transformer import TransformerDenseDecoder, TransformerMoEDecoder

        dense = TransformerDenseDecoder(
            model_dim=64, num_heads=2, num_kv_heads=2, dropout=0.0, use_triton=True
        )
        self.assertTrue(dense.attn.use_triton)
        moe = TransformerMoEDecoder(
            model_dim=64, num_heads=2, num_kv_heads=2, dropout=0.0, use_triton=True
        )
        self.assertTrue(moe.attn.use_triton)
        default = TransformerDenseDecoder(
            model_dim=64, num_heads=2, num_kv_heads=2, dropout=0.0
        )
        self.assertFalse(default.attn.use_triton)

    @unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
    def test_raw_blocks_torch_export(self):
        from codon.block.attention import (
            AttentionOutput,
            GatedDeltaAttention,
            KimiDeltaAttention,
            MultiHeadAttention,
        )

        B, L, D = 1, 32, 64
        x = torch.randn(B, L, D, device=DEVICE)

        class MhaBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = MultiHeadAttention(
                    64, 2, num_kv_heads=2, use_qk_norm=False, dropout=0.0
                )

            def forward(self, x):
                return self.attn(x)

        class GdnBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = GatedDeltaAttention(
                    64, 2, head_k_dim=16, expand_v=1.0, chunk_size=16, dropout=0.0
                )

            def forward(self, x):
                return self.attn(x)

        class KdaBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = KimiDeltaAttention(
                    64, 2, head_k_dim=16, expand_v=1.0, chunk_size=16, dropout=0.0
                )

            def forward(self, x):
                return self.attn(x)

        for name, cls in (('mha', MhaBlock), ('gdn', GdnBlock), ('kda', KdaBlock)):
            with self.subTest(name=name):
                m = cls().eval().to(DEVICE)
                ep = torch.export.export(m, (x,))
                out = ep.module()(x)
                self.assertIsInstance(out, AttentionOutput)
                self.assertEqual(tuple(out.output.shape), (B, L, D))

    def test_linear_attention_training_gradient(self):
        from codon.block.attention.base import BasicLinearAttention

        torch.manual_seed(0)
        block = BasicLinearAttention(
            16, 2, num_kv_heads=2, dropout=0.0, feature_map='elu'
        ).to(DEVICE).train()
        x = torch.randn(1, 6, 16, device=DEVICE, requires_grad=True)
        out = block(x).output
        grad = torch.autograd.grad(out[:, -1].sum(), x)[0]
        # Every token must receive a gradient, not only the last one.
        self.assertTrue(torch.all(grad.abs().sum(dim=(0, 2)) > 0))

        # Compare with a manual recurrence (no cache) using the same weights.
        B, L, _ = x.shape
        q = block.reshape_q(block.q_proj(x), L, B)
        k = block.reshape_kv(block.k_proj(x), L, B).repeat_interleave(block.num_kv_queries, dim=1)
        v = block.reshape_kv(block.v_proj(x), L, B).repeat_interleave(block.num_kv_queries, dim=1)
        qf, kf = block._feature(q), block._feature(k)
        state = None
        norm = None
        outs = []
        for t in range(L):
            inc = torch.matmul(kf[:, :, t:t+1].transpose(-1, -2), v[:, :, t:t+1])
            state = inc if state is None else state + inc
            zi = kf[:, :, t:t+1].sum(dim=-1)
            norm = zi if norm is None else norm + zi
            num = torch.matmul(qf[:, :, t:t+1], state)
            den = (qf[:, :, t:t+1] * norm.unsqueeze(-1)).sum(dim=-1, keepdim=True)
            outs.append((num / (den + block.eps)).transpose(1, 2).reshape(B, 1, -1))
        ref = block.o_proj(torch.cat(outs, dim=1))
        ref_grad = torch.autograd.grad(ref[:, -1].sum(), x)[0]
        self.assertLess(_maxdiff(grad, ref_grad), 1e-6)

        # Incremental decoding with the cache still matches a full prefill.
        block.eval()
        with torch.no_grad():
            full = block(x.detach()).output
            cache = block.cache_type()()
            dec = torch.cat(
                [block(x.detach()[:, t:t+1], past_key_value=cache).output for t in range(L)],
                dim=1,
            )
        self.assertLess(_maxdiff(full, dec), 1e-5)
        self.assertEqual(cache.seq_length, L)

    def test_fourier_cache_continuation_and_type(self):
        from codon.block.fourier import MultiHeadFourier
        from codon.model.cache import FourierLayerCache, KVLayerCache

        torch.manual_seed(0)
        block = MultiHeadFourier(32, 2).to(DEVICE).eval()
        x = torch.randn(2, 8, 32, device=DEVICE)
        with torch.no_grad():
            full = block(x).output
            cache = FourierLayerCache()
            dec = torch.cat(
                [block(x[:, t:t+1], past_key_value=cache).output for t in range(8)],
                dim=1,
            )
            self.assertLess(_maxdiff(full, dec), 1e-5)
            for split in (3, 4, 5):
                c = FourierLayerCache()
                o1 = block(x[:, :split], past_key_value=c).output
                o2 = block(x[:, split:], past_key_value=c).output
                self.assertLess(_maxdiff(torch.cat([o1, o2], dim=1), full), 1e-5)
        with self.assertRaises(TypeError):
            block(x[:, :2], past_key_value=KVLayerCache())
        with self.assertRaises(TypeError):
            block(x[:, :2], past_key_value=torch.zeros(2, 2, 0, 16, device=DEVICE))

    def test_mha_partial_rope_and_cache(self):
        from codon.block.attention import MultiHeadAttention
        from codon.block.embedding import RotaryEmbedding
        from codon.model.cache import KVLayerCache

        torch.manual_seed(0)
        block = MultiHeadAttention(
            32, 2, num_kv_heads=2, dropout=0.0, rope_dim=8
        ).to(DEVICE).eval()
        rope = RotaryEmbedding(8, max_len=32).to(DEVICE)
        x = torch.randn(2, 8, 32, device=DEVICE)
        with torch.no_grad():
            full = block(x, position_emb=rope, embedding_start=0).output
            cache = KVLayerCache()
            dec = torch.cat([
                block(x[:, t:t+1], position_emb=rope, embedding_start=t,
                      past_key_value=cache).output
                for t in range(8)
            ], dim=1)
            self.assertLess(_maxdiff(full, dec), 1e-5)
            cache2 = KVLayerCache()
            o1 = block(x[:, :4], position_emb=rope, embedding_start=0,
                       past_key_value=cache2).output
            o2 = block(x[:, 4:], position_emb=rope, embedding_start=4,
                       past_key_value=cache2).output
            self.assertLess(_maxdiff(torch.cat([o1, o2], dim=1), full), 1e-5)
        with self.assertRaises(ValueError):
            MultiHeadAttention(32, 2, num_kv_heads=2, rope_dim=16)

    def test_manifold_loss_dtype(self):
        from codon.block.manifold import BasicManifoldLinear

        layer = BasicManifoldLinear(8, 16).to(dtype=torch.bfloat16)
        self.assertEqual(layer.loss_cosine.dtype, torch.bfloat16)
        loss = layer.compute_loss()
        self.assertEqual(loss.cosine.dtype, torch.bfloat16)
        self.assertEqual(loss.laplacian.dtype, torch.bfloat16)


class TestUtilsDataKitLossCompatibility(unittest.TestCase):
    def test_grpo_advantages_and_kl_estimators(self):
        from codon.loss.rl.grpo import GRPOLoss

        adv = GRPOLoss.group_advantages(torch.tensor([[1.5], [2.0]]))
        self.assertTrue(torch.isfinite(adv).all())
        self.assertEqual(adv.abs().max().item(), 0.0)

        rewards = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        expected = (rewards - rewards.mean(-1, keepdim=True)) / (
            rewards.std(-1, keepdim=True) + 1e-6
        )
        self.assertTrue(torch.allclose(GRPOLoss.group_advantages(rewards), expected))

        torch.manual_seed(0)
        policy = torch.randn(2, 4, requires_grad=True)
        old = torch.randn(2, 4)
        advantages = torch.randn(2, 4)
        mask = torch.ones(2, 4)
        ref = torch.randn(2, 4)
        ratio = torch.exp(policy - old)
        policy_loss = (-torch.min(
            ratio * advantages,
            torch.clamp(ratio, 0.8, 1.2) * advantages,
        )).mean()
        lr_ref = policy - ref
        for estimator, kl in (
            ('k1', lr_ref),
            ('k3', torch.exp(lr_ref) - lr_ref - 1.0),
        ):
            with self.subTest(estimator=estimator):
                loss = GRPOLoss(kl_beta=0.5, kl_estimator=estimator).forward(
                    policy_logprobs=policy,
                    old_logprobs=old,
                    advantages=advantages,
                    token_mask=mask,
                    ref_logprobs=ref,
                ).loss
                self.assertTrue(torch.allclose(loss, policy_loss + 0.5 * kl.mean()))

    def test_flat_dataset_shuffle_consistency(self):
        import json
        import tempfile
        from codon.data.flatdata import FlatDataset, MappedFlatDataset

        rows = [
            {'id': i, 'val': i * 10, 'payload': {'j': i}}
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'data.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row) + '\n')
            for in_memory in (True, False):
                with self.subTest(in_memory=in_memory):
                    full = FlatDataset(path, in_memory=in_memory, shuffle=True)
                    order = list(full._indices)
                    column = full['val']
                    mapped = MappedFlatDataset(
                        full,
                        lambda r: {'id': r['id'], 'double': r['val'] * 2},
                        in_memory=in_memory,
                    )
                    nested = full['payload'].to_flat_dataset()
                    for i in range(6):
                        self.assertEqual(column[i], full[i]['val'])
                        self.assertEqual(column[i], rows[order[i]]['val'])
                        self.assertEqual(mapped[i]['id'], rows[order[i]]['id'])
                        self.assertEqual(nested[i]['j'], rows[order[i]]['payload']['j'])

    def test_image_combined_loss_init_and_dtype(self):
        from unittest import mock
        import codon.loss.image as image_mod
        from codon.loss.image import ImageCombinedLoss, PerceptualFeatureExtractor

        loss = ImageCombinedLoss(weight_l1=1.0, device=torch.device('cpu'))
        pred = torch.randn(2, 3, 8, 8, requires_grad=True)
        target = torch.randn(2, 3, 8, 8)
        out = loss(pred, target)
        self.assertTrue(torch.allclose(out.loss, (pred - target).abs().mean()))
        out.loss.backward()
        self.assertIsNotNone(pred.grad)

        zero = ImageCombinedLoss(weight_l1=None, weight_l2=None, device=torch.device('cpu'))
        self.assertIsInstance(zero(pred, target).loss, torch.Tensor)

        fake_paths = {
            'vgg19': torch.nn.Sequential(nn.Conv2d(3, 2, 3, padding=1)),
        }
        with mock.patch.object(image_mod.models, 'vgg19',
                               return_value=mock.Mock(features=fake_paths['vgg19'])):
            extractor = PerceptualFeatureExtractor(
                network='vgg19', layer_indices=[0], requires_grad=False
            )
        feats = extractor(torch.randn(2, 3, 8, 8, dtype=torch.bfloat16))
        self.assertEqual(feats.dtype, torch.float32)

    def test_lora_precision_cast(self):
        from codon.utils.lora import inject, cast_lora_precision

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(8, 8)

            def forward(self, x):
                return self.fc(x)

        model = M()
        inject(model, target_modules=['fc'], r=2, lora_alpha=4, lora_dropout=0.0)
        cast_lora_precision(model, torch.bfloat16)
        for name in ('lora_a', 'lora_b'):
            param = getattr(model.fc, name)
            self.assertEqual(param.dtype, torch.bfloat16)
            self.assertIsInstance(param, nn.Parameter)
        cast_lora_precision(model, torch.float64)
        self.assertEqual(model.fc.lora_a.dtype, torch.float64)
        self.assertEqual(model.fc.lora_b.dtype, torch.float64)

    def test_chat_restores_training_mode(self):
        import contextlib
        import io
        from unittest import mock
        import codon.utils.generate as gen_mod
        import codon.kit.train.language as lang_mod
        from codon.utils.generate import chat

        class FakeModel:
            def __init__(self, training):
                self.training = training

            def eval(self):
                self.training = False
                return self

            def train(self, mode=True):
                self.training = bool(mode)
                return self

        with mock.patch.object(gen_mod, 'model_modalities', side_effect=RuntimeError('boom')):
            for was_training in (True, False):
                with self.subTest(was_training=was_training):
                    model = FakeModel(was_training)
                    stream = chat(model, None, torch.device('cpu'), [])
                    with self.assertRaises(RuntimeError):
                        next(stream)
                    self.assertEqual(model.training, was_training)

        with mock.patch.object(lang_mod, 'modal_config', side_effect=RuntimeError('boom')):
            for was_training in (True, False):
                with self.subTest(run_chat_turn=True, was_training=was_training):
                    model = FakeModel(was_training)
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertIsNone(
                            lang_mod.run_chat_turn(model, None, 'cpu', step=1)
                        )
                    self.assertEqual(model.training, was_training)

    def test_transforms_manifold_and_text_utils(self):
        import tempfile
        from contextlib import contextmanager
        from unittest import mock
        from codon.utils.transforms import AddGaussianNoise
        from codon.utils.layer.manifold import to_manifold, to_linear
        from codon.block.manifold import BasicManifoldLinear

        for dtype in (torch.float32, torch.bfloat16):
            x = torch.zeros(4, 4, dtype=dtype)
            y = AddGaussianNoise(0.0, 0.01)(x)
            self.assertEqual(y.dtype, dtype)
            self.assertEqual(y.device, x.device)

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(4, 3, bias=False)
                self.b = nn.Linear(3, 2, bias=True)

            def forward(self, x):
                return self.b(self.a(x))

        for use_exp in (False, True):
            with self.subTest(use_exp=use_exp):
                model = M().to(torch.float64)
                to_manifold(model, use_exp=use_exp)
                self.assertEqual(model.a.weight.dtype, torch.float64)
                y = model(torch.randn(2, 4, dtype=torch.float64))
                self.assertEqual(tuple(y.shape), (2, 2))
                to_linear(model)
                self.assertEqual(model.b.weight.dtype, torch.float64)
                self.assertIsNotNone(model.b.bias)

        class B(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = BasicManifoldLinear(4, 3)

        bm = B()
        to_linear(bm)
        self.assertIsInstance(bm.c, nn.Linear)
        self.assertIsNone(bm.c.bias)

        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            from codon.data.text import TextFileDataset
        except ImportError:
            pass
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, 'texts.parquet')
                pq.write_table(pa.table({'content': [None, 'hello', None]}), path)
                self.assertEqual(
                    TextFileDataset(path, lazy_mode=False).data,
                    ['', 'hello', ''],
                )

    def test_token_mask_tuple(self):
        from codon.utils.mask import TokenMask, MaskMode

        class Enc:
            def __init__(self, ids):
                self.ids = ids

        class Tok:
            def encode(self, text):
                return Enc([1, 2, 3, 2])

            def token_to_id(self, token):
                return {'<sep>': 2}.get(token)

        masked = TokenMask(Tok()).mask(
            'abc', ('<sep>',), mode=MaskMode.FIRST_MASK_PRE
        )
        self.assertEqual(masked.mask.tolist(), [0, 0, 1, 1])


class TestChunkFp64(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_chunk_fp64_precision_preserved(self):
        torch.manual_seed(0)
        B, H, L, Dk, Dv = 1, 2, 48, 16, 16
        q = torch.randn(B, H, L, Dk, device=DEVICE, dtype=torch.float64)
        k = torch.randn(B, H, L, Dk, device=DEVICE, dtype=torch.float64)
        k = k / k.norm(dim=-1, keepdim=True)
        v = torch.randn(B, H, L, Dv, device=DEVICE, dtype=torch.float64)
        beta = torch.rand(B, H, L, device=DEVICE, dtype=torch.float64)
        g = -torch.rand(B, H, L, device=DEVICE, dtype=torch.float64)
        o64, s64 = chunk_gated_delta_rule(q, k, v, beta, g, chunk_size=16)
        o32, _ = chunk_gated_delta_rule(
            q.float(), k.float(), v.float(), beta.float(), g.float(), chunk_size=16
        )
        self.assertEqual(o64.dtype, torch.float64)
        self.assertEqual(s64.dtype, torch.float64)
        self.assertLess(_maxdiff(o64, o32), 1e-4)

        g4 = -torch.rand(B, H, L, Dk, device=DEVICE, dtype=torch.float64)
        o64, s64 = chunk_kimi_delta_rule(q, k, v, beta, g4, chunk_size=16)
        o32, _ = chunk_kimi_delta_rule(
            q.float(), k.float(), v.float(), beta.float(), g4.float(), chunk_size=16
        )
        self.assertEqual(o64.dtype, torch.float64)
        self.assertEqual(s64.dtype, torch.float64)
        self.assertLess(_maxdiff(o64, o32), 1e-4)


if __name__ == '__main__':
    unittest.main()
