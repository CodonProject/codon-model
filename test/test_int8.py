import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.qat.int8 import (
    HAS_TRITON,
    dequantize,
    int8_gemm,
    quantize_per_channel,
    quantize_per_token,
    w8a8_linear,
)
from codon.qat import Int8Linear, apply_int8_qat, export_int8_weight

CUDA = torch.cuda.is_available()


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float()
    b = b.float()
    return (a - b).norm().item() / b.norm().clamp_min(1e-8).item()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


class TestQuantize(unittest.TestCase):
    def test_per_token_roundtrip(self):
        x = torch.randn(64, 128)
        q, s = quantize_per_token(x)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(tuple(q.shape), (64, 128))
        self.assertEqual(tuple(s.shape), (64, 1))
        self.assertLess(_rel_err(dequantize(q, s, dtype=torch.float32), x), 2e-2)

    def test_per_token_all_zero_row(self):
        x = torch.zeros(3, 8)
        x[1] = 100.0
        q, s = quantize_per_token(x)
        self.assertEqual(q[0].abs().max().item(), 0)
        self.assertEqual(q[1].abs().max().item(), 127)

    def test_per_channel_scale_shape(self):
        w = torch.randn(32, 64) * 3.0
        q, s = quantize_per_channel(w)
        self.assertEqual(tuple(s.shape), (32, 1))
        self.assertLess(_rel_err(dequantize(q, s, dtype=torch.float32), w), 2e-2)

    def test_int8_range(self):
        x = torch.randn(16, 16) * 1e3
        q, _ = quantize_per_token(x)
        self.assertLessEqual(q.abs().max().item(), 127)

    def test_triton_quantize_matches_torch(self):
        if not (CUDA and HAS_TRITON):
            self.skipTest('requires CUDA + Triton')
        torch.manual_seed(0)
        x = torch.randn(128, 512, device='cuda', dtype=torch.bfloat16)
        q1, s1 = quantize_per_token(x)
        xx = x.float()
        amax = xx.abs().amax(dim=-1, keepdim=True)
        sc = (amax / 127.0).clamp_min(1e-5)
        q2 = torch.round(xx / sc).clamp_(-127.0, 127.0).to(torch.int8)
        # Rounding style (half-even vs hardware round) may differ by one integer step
        self.assertLessEqual((q1.int() - q2.int()).abs().max().item(), 1)
        self.assertLess((s1 - sc).abs().max().item(), 1e-6)

    def test_triton_quantize_keeps_zero(self):
        if not (CUDA and HAS_TRITON):
            self.skipTest('requires CUDA + Triton')
        x = torch.zeros(8, 512, device='cuda', dtype=torch.bfloat16)
        q, s = quantize_per_token(x)
        self.assertEqual(q.abs().max().item(), 0)
        self.assertTrue(torch.isfinite(s).all())


class TestGemm(unittest.TestCase):
    def _inputs(self, M=128, K=256, N=96, seed=0):
        torch.manual_seed(seed)
        x = torch.randn(M, K)
        w = torch.randn(N, K)
        xq, sx = quantize_per_token(x)
        wq, sw = quantize_per_channel(w)
        return x, w, xq, sx, wq, sw

    def test_fallback_close_to_bf16(self):
        # CPU takes the torch fallback
        x, w, xq, sx, wq, sw = self._inputs(K=40)  # K not 16-aligned
        out = int8_gemm(xq, wq, sx, sw)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertLess(_rel_err(out, x @ w.t()), 3e-2)

    def test_triton_close_to_bf16(self):
        if not (CUDA and HAS_TRITON):
            self.skipTest('requires CUDA + Triton')
        x, w, xq, sx, wq, sw = self._inputs(M=512, K=768, N=256)
        out = int8_gemm(xq, wq, sx, sw)
        self.assertLess(_rel_err(out, x @ w.t()), 3e-2)

    def test_triton_matches_int_mm(self):
        if not (CUDA and HAS_TRITON):
            self.skipTest('requires CUDA + Triton')
        x, w, xq, sx, wq, sw = self._inputs(M=256, K=512, N=128)
        out = int8_gemm(
            xq.cuda(), wq.cuda(), sx.cuda(), sw.cuda()
        )
        ref = torch._int_mm(xq.cuda(), wq.cuda().t().contiguous()).float()
        ref = ref * sx.cuda() * sw.cuda().t()
        self.assertLess((out.float() - ref).abs().max().item(), 0.25)

    def test_bias(self):
        x, w, xq, sx, wq, sw = self._inputs(M=32, K=64, N=48)
        bias = torch.randn(48)
        out = int8_gemm(xq, wq, sx, sw, bias=bias)
        self.assertLess(_rel_err(out, x @ w.t() + bias), 3e-2)

    def test_w8a8_linear_3d(self):
        torch.manual_seed(1)
        x = torch.randn(2, 5, 64)
        w = torch.randn(32, 64)
        out = w8a8_linear(x, w)
        self.assertEqual(tuple(out.shape), (2, 5, 32))
        self.assertLess(_rel_err(out, x @ w.t()), 3e-2)


class TestInt8Linear(unittest.TestCase):
    def test_matches_from_linear_output(self):
        torch.manual_seed(0)
        ref = nn.Linear(64, 32)
        qat = Int8Linear.from_linear(ref)
        x = torch.randn(16, 64)
        self.assertLess(_rel_err(qat(x), ref(x)), 3e-2)

    def test_shapes(self):
        layer = Int8Linear(32, 16)
        self.assertEqual(tuple(layer(torch.randn(4, 7, 32)).shape), (4, 7, 16))

    def test_bias_absent(self):
        layer = Int8Linear(8, 8, bias=False)
        self.assertIsNone(layer.bias)

    def test_grads_match_linear(self):
        torch.manual_seed(0)
        ref = nn.Linear(64, 32)
        qat = Int8Linear.from_linear(ref)
        x = torch.randn(64, 64, requires_grad=True)
        g = torch.randn(64, 32)

        out_ref = ref(x)
        out_ref.backward(g)

        qat.weight.grad = None
        x2 = x.detach().clone().requires_grad_(True)
        qat(x2).backward(g)

        self.assertGreater(_cos(qat.weight.grad, ref.weight.grad), 0.99)
        self.assertGreater(_cos(x2.grad, x.grad), 0.99)

    def test_grads_save_int8_mode(self):
        torch.manual_seed(0)
        layer = Int8Linear(64, 32, save_int8_activations=True)
        x = torch.randn(32, 64, requires_grad=True)
        layer(x).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_export_int8_weight(self):
        layer = Int8Linear(16, 8)
        wq, sw, bias = export_int8_weight(layer)
        self.assertEqual(wq.dtype, torch.int8)
        self.assertEqual(tuple(wq.shape), (8, 16))
        self.assertEqual(tuple(sw.shape), (8, 1))
        self.assertIsNotNone(bias)

    def test_bf16_forward(self):
        layer = Int8Linear(64, 32).to(torch.bfloat16)
        x = torch.randn(8, 64, dtype=torch.bfloat16)
        out = layer(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all())

    def test_freeze_is_bit_identical(self):
        torch.manual_seed(0)
        # 64 -> 32 is a narrow layer: `int8_fast_path_enabled` sends it to the bf16 path,
        # so before/after freeze naturally differ; only forcing int8 verifies that freezing changes the compute path but not the numerics.
        layer = Int8Linear(64, 32, force_int8=True)
        x = torch.randn(16, 64)
        before = layer(x)
        layer.freeze()
        self.assertTrue(layer._frozen)
        self.assertEqual(layer.weight_i8.dtype, torch.int8)
        after = layer(x)
        # Same weights and quantisation -> outputs must be bit-exact
        self.assertLess(_rel_err(after, before), 1e-6)
        layer.unfreeze()
        self.assertFalse(layer._frozen)
        self.assertIsNone(layer.weight_i8)

    def test_narrow_layer_falls_back_to_bf16(self):
        '''Narrow layers (N < 256) should degrade to plain bf16 instead of paying quantisation costs.'''
        from codon.qat import int8_fast_path_enabled

        self.assertFalse(int8_fast_path_enabled(64, 32))
        self.assertTrue(int8_fast_path_enabled(768, 768))

        torch.manual_seed(0)
        layer = Int8Linear(64, 32)
        x = torch.randn(16, 64)
        ref = F.linear(x, layer.weight, layer.bias)
        # The fallback is just `F.linear` + bias, allowing last-bit epilogue differences
        self.assertLess(_rel_err(layer(x), ref), 1e-6)

    def test_frozen_backward_skips_weight_grad(self):
        layer = Int8Linear(32, 16).freeze()
        x = torch.randn(8, 32, requires_grad=True)
        layer(x).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNone(layer.weight.grad)

    def test_frozen_buffers_not_in_state_dict(self):
        layer = Int8Linear(16, 8).freeze()
        keys = set(layer.state_dict().keys())
        self.assertNotIn('weight_i8', keys)
        self.assertNotIn('weight_scale', keys)
        self.assertIn('weight', keys)


class TestApplyQAT(unittest.TestCase):
    def test_replaces_ffn_but_not_router(self):
        from codon.block.moe import MoE

        torch.manual_seed(0)
        moe = MoE(model_dim=16, top_k=2, num_experts=4, num_shared_experts=0)
        # Disable dropout first so numerics are comparable
        for m in moe.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        moe.eval()

        x = torch.randn(2, 3, 16)
        with torch.no_grad():
            ref = moe(x).output

        n = apply_int8_qat(moe)
        self.assertGreater(n, 0)
        self.assertIsInstance(moe.gate, nn.Linear, 'router must stay high precision')
        self.assertIsInstance(moe.experts[0].fc1, Int8Linear)
        self.assertIsInstance(moe.experts[0].fc2, Int8Linear)

        with torch.no_grad():
            out = moe(x).output
        self.assertLess(_rel_err(out, ref), 5e-2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
