import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.qat.int4 import (
    DEFAULT_GROUP_SIZE,
    INT4_MAX,
    dequantize_int4,
    int4_gemm,
    pack_int4,
    quantize_weight_int4,
    unpack_int4,
    w4a8_linear,
)
from codon.qat.int8 import quantize_per_channel, quantize_per_token
from codon.qat import (
    QATPolicy,
    Int4Linear,
    Int8Linear,
    apply_int4_qat_by_name,
    apply_qat_by_name,
    export_int4_weight,
    fused_gate_up_int4,
    int4_fast_path_enabled,
    int4_pair_enabled,
    qat_summary,
)

CUDA = torch.cuda.is_available()


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float()
    b = b.float()
    return (a - b).norm().item() / b.norm().clamp_min(1e-8).item()


def _dev(dtype=torch.float32):
    return dict(device='cuda' if CUDA else 'cpu', dtype=dtype)


class TestPack(unittest.TestCase):
    def test_roundtrip_exact(self):
        q = torch.randint(-INT4_MAX, INT4_MAX + 1, (37, 128), dtype=torch.int8)
        packed = pack_int4(q)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(packed.shape), (37, 64))
        out = unpack_int4(packed)
        self.assertEqual(out.dtype, torch.int8)
        self.assertTrue(torch.equal(out, q))

    def test_negative_full_range(self):
        q = torch.full((4, 8), -INT4_MAX, dtype=torch.int8)
        q[:, 1::2] = INT4_MAX
        self.assertTrue(torch.equal(unpack_int4(pack_int4(q)), q))

    def test_triton_matches_torch(self):
        if not (CUDA and hasattr(torch, 'cuda')):
            self.skipTest('CUDA kernel only')
        # Only above `_UNPACK_MIN_NUMEL` does unpacking take the Triton path.
        q = torch.randint(-INT4_MAX, INT4_MAX + 1, (512, 512), dtype=torch.int8, device='cuda')
        packed = pack_int4(q)
        fast = unpack_int4(packed)
        slow = pack_int4(q).cpu()
        ref = torch.stack(((slow & 0x0F).to(torch.int16) - 8,
                           ((slow >> 4) & 0x0F).to(torch.int16) - 8), dim=-1)
        ref = ref.reshape(512, 512).to(torch.int8).cuda()
        self.assertTrue(torch.equal(fast, ref))

    def test_odd_k_rejected(self):
        with self.assertRaises(ValueError):
            pack_int4(torch.zeros(4, 7, dtype=torch.int8))


class TestWeightQuant(unittest.TestCase):
    def test_shapes_and_range(self):
        w = torch.randn(64, 128) * 0.02
        packed, scale = quantize_weight_int4(w)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(packed.shape), (64, 64))
        self.assertEqual(tuple(scale.shape), (64, 1))
        q = unpack_int4(packed)
        self.assertLessEqual(q.abs().max().item(), INT4_MAX)

    def test_zero_row_safe(self):
        w = torch.zeros(3, 8)
        packed, scale = quantize_weight_int4(w)
        self.assertTrue(torch.all(unpack_int4(packed) == 0))
        self.assertTrue(torch.all(scale > 0))

    def test_error_level_is_4bit(self):
        # per-channel int4 error should land in the 'a few to a dozen percent' range,
        # not int8's ~1%; this assertion also guards against future scale breakage.
        w = torch.randn(64, 128) * 0.02
        packed, scale = quantize_weight_int4(w)
        err = _rel_err(dequantize_int4(packed, scale), w)
        self.assertGreater(err, 1e-2)
        self.assertLess(err, 0.2)

    def test_dequantize_dtype(self):
        w = torch.randn(8, 16)
        packed, scale = quantize_weight_int4(w)
        out = dequantize_int4(packed, scale, dtype=torch.bfloat16)
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_group_wise_shapes_and_error(self):
        # group-wise scales are one per K/G group: error must be strictly lower than per-channel.
        w = torch.randn(64, 256) * 0.02
        packed_c, scale_c = quantize_weight_int4(w)
        packed_g, scale_g = quantize_weight_int4(w, group_size=64)
        self.assertEqual(tuple(scale_g.shape), (64, 4))
        err_c = _rel_err(dequantize_int4(packed_c, scale_c), w)
        err_g = _rel_err(dequantize_int4(packed_g, scale_g, group_size=64), w)
        self.assertLess(err_g, err_c)
        self.assertGreater(err_g, 1e-2)

    def test_group_size_validation(self):
        w = torch.randn(8, 64)
        with self.assertRaises(ValueError):
            quantize_weight_int4(w, group_size=48)  # does not divide K
        with self.assertRaises(ValueError):
            quantize_weight_int4(w, group_size=0)
        with self.assertRaises(ValueError):
            quantize_weight_int4(w, group_size=-8)

    def test_default_group_size_is_even(self):
        self.assertEqual(DEFAULT_GROUP_SIZE % 2, 0)
        self.assertGreaterEqual(DEFAULT_GROUP_SIZE, 32)


class TestInt4Gemm(unittest.TestCase):
    def _inputs(self, m=64, k=128, n=256):
        torch.manual_seed(0)
        x = torch.randn(m, k, **_dev(torch.bfloat16))
        w = torch.randn(n, k, **_dev(torch.bfloat16)) * 0.02
        xq, sx = quantize_per_token(x)
        w4, s4 = quantize_weight_int4(w)
        return x, w, xq, sx, w4, s4

    def test_matches_dequant_reference(self):
        _, _, xq, sx, w4, s4 = self._inputs()
        out = int4_gemm(xq, w4, sx, s4)
        ref = (xq.float() * sx.float()) @ (dequantize_int4(w4, s4, dtype=torch.float32).T)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertLess(_rel_err(out, ref), 5e-3)

    @unittest.skipUnless(CUDA, 'Triton kernel only')
    def test_fused_kernel_matches_unpack_path(self):
        _, _, xq, sx, w4, s4 = self._inputs(64, 128, 512)
        a = int4_gemm(xq, w4, sx, s4)
        b = int4_gemm(xq, w4, sx, s4, fused=True)
        self.assertLess(_rel_err(a, b), 1e-2)

    @unittest.skipUnless(CUDA, 'Triton kernel only')
    def test_bias_added(self):
        _, _, xq, sx, w4, s4 = self._inputs()
        bias = torch.randn(256, **_dev(torch.bfloat16))
        a = int4_gemm(xq, w4, sx, s4)
        b = int4_gemm(xq, w4, sx, s4, bias=bias)
        # Subtracting back, the bias is already part of the bf16 result, so tolerance is relaxed to bf16 rounding.
        self.assertLess(_rel_err(b - bias, a), 2e-2)

    def test_w4a8_linear_close_to_bf16(self):
        _, w, xq, sx, w4, s4 = self._inputs()
        x = torch.randn(64, 128, **_dev(torch.bfloat16))
        out = w4a8_linear(x, w)
        ref = F.linear(x, w, None)
        # 4-bit weights + 8-bit activations: relative error around 10% while cosine stays high.
        self.assertLess(_rel_err(out, ref), 0.2)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
        self.assertGreater(cos.item(), 0.98)

    def test_group_wise_matches_reference(self):
        # group-wise goes 'unpack + per-group scale' and must match the float32 dequant reference.
        xq, sx, w4, s4 = self._inputs(64, 256, 256)[2:]
        ref = (xq.float() * sx.float()) @ dequantize_int4(w4, s4, dtype=torch.float32).T
        out = int4_gemm(xq, w4, sx, s4, group_size=64)
        self.assertLess(_rel_err(out, ref), 5e-3)

    def test_small_group_falls_back_but_stays_correct(self):
        # GROUP < 32 leaves tl.dot's contraction dim too small, so it falls back to torch: slow but correct.
        xq, sx, w4, s4 = self._inputs(32, 128, 128)[2:]
        packed, scale = quantize_weight_int4(
            dequantize_int4(w4, s4, dtype=torch.float32), group_size=16)
        ref = (xq.float() * sx.float()) @ dequantize_int4(
            packed, scale, dtype=torch.float32, group_size=16).T
        out = int4_gemm(xq, packed, sx, scale, group_size=16)
        self.assertLess(_rel_err(out, ref), 5e-3)


class TestInt4Linear(unittest.TestCase):
    def _pair(self, in_features=256, out_features=512, seed=0):
        torch.manual_seed(seed)
        lin = nn.Linear(in_features, out_features, bias=True, **_dev(torch.bfloat16))
        layer = Int4Linear.from_linear(lin, force_int4=True).to(**_dev(torch.bfloat16))
        return lin, layer

    def test_shapes(self):
        _, layer = self._pair()
        x = torch.randn(8, 5, 256, **_dev(torch.bfloat16))
        y = layer(x)
        self.assertEqual(tuple(y.shape), (8, 5, 512))
        self.assertEqual(y.dtype, torch.bfloat16)

    def test_matches_from_linear_output(self):
        lin, layer = self._pair()
        x = torch.randn(32, 256, **_dev(torch.bfloat16))
        self.assertLess(_rel_err(layer(x), lin(x)), 0.15)

    def test_grads_flow(self):
        _, layer = self._pair()
        x = torch.randn(16, 256, **_dev(torch.bfloat16))
        layer(x).float().sum().backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertIsNotNone(layer.bias.grad)

    def test_save_int4_activations_path(self):
        torch.manual_seed(0)
        lin = nn.Linear(256, 512, bias=False, **_dev(torch.bfloat16))
        layer = Int4Linear.from_linear(lin, save_int4_activations=True,
                                       force_int4=True).to(**_dev(torch.bfloat16))
        x = torch.randn(16, 256, **_dev(torch.bfloat16))
        layer(x).float().sum().backward()
        self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_narrow_layer_falls_back_to_bf16(self):
        self.assertFalse(int4_fast_path_enabled(256, 128))
        self.assertTrue(int4_fast_path_enabled(256, 512))
        torch.manual_seed(0)
        lin = nn.Linear(256, 128, bias=True, **_dev(torch.bfloat16))
        layer = Int4Linear.from_linear(lin).to(**_dev(torch.bfloat16))
        x = torch.randn(16, 256, **_dev(torch.bfloat16))
        self.assertTrue(torch.equal(layer(x), F.linear(x, layer.weight, None) + layer.bias))

    def test_force_int4_bypasses_heuristic(self):
        torch.manual_seed(0)
        lin = nn.Linear(256, 128, bias=True, **_dev(torch.bfloat16))
        layer = Int4Linear.from_linear(lin, force_int4=True).to(**_dev(torch.bfloat16))
        x = torch.randn(16, 256, **_dev(torch.bfloat16))
        self.assertFalse(torch.equal(layer(x), F.linear(x, layer.weight, layer.bias)))

    def test_frozen_small_rows_falls_back_to_master(self):
        # No force_int4: its semantics are 'force quantisation even when frozen' (same as int8).
        torch.manual_seed(0)
        lin = nn.Linear(256, 512, bias=True, **_dev(torch.bfloat16))
        layer = Int4Linear.from_linear(lin).to(**_dev(torch.bfloat16))
        layer.freeze()
        x = torch.randn(4, 256, **_dev(torch.bfloat16))
        expected = F.linear(x, layer.weight.detach(), None) + layer.bias
        self.assertTrue(torch.equal(layer(x), expected))

    def test_frozen_large_rows_uses_int4(self):
        _, layer = self._pair()
        layer.freeze()
        x = torch.randn(1024, 256, **_dev(torch.bfloat16))
        out = layer(x)
        ref = F.linear(x, layer.weight.detach(), layer.bias)
        rel = _rel_err(out, ref)
        self.assertGreater(rel, 1e-4)   # the quantised path really ran
        self.assertLess(rel, 0.2)

    def test_unfreeze_restores_qat(self):
        _, layer = self._pair()
        layer.freeze()
        layer.unfreeze()
        self.assertIsNone(layer.weight_u4)
        x = torch.randn(16, 256, **_dev(torch.bfloat16))
        layer(x).float().sum().backward()
        self.assertIsNotNone(layer.weight.grad)

    def test_from_linear_does_not_consume_rng(self):
        torch.manual_seed(0)
        lin = nn.Linear(256, 512, bias=True, **_dev(torch.bfloat16))
        torch.manual_seed(1234)
        first = torch.randn(4)
        second = torch.randn(4)
        # Re-run after resetting the same seed: inserting `from_linear` in between must not change the second draw.
        torch.manual_seed(1234)
        again_first = torch.randn(4)
        Int4Linear.from_linear(lin)
        again_second = torch.randn(4)
        self.assertTrue(torch.equal(first, again_first))
        self.assertTrue(torch.equal(second, again_second))

    def test_export_int4_weight(self):
        _, layer = self._pair()
        packed, scale, bias = export_int4_weight(layer)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(scale.shape), (512, 1))
        self.assertIsNotNone(bias)

    def test_odd_in_features_rejected(self):
        with self.assertRaises(ValueError):
            Int4Linear(255, 512)


class TestInt4Policy(unittest.TestCase):
    def _model(self):
        return nn.Sequential(
            nn.Linear(64, 64),
            nn.Sequential(nn.Linear(64, 128)),
        )

    def test_bits_selects_layer_type(self):
        m = self._model()
        n = apply_qat_by_name(m, QATPolicy(include=('',), exclude=(), bits=4))
        self.assertEqual(n, 2)
        self.assertTrue(all(isinstance(mm, Int4Linear) for mm in m.modules()
                            if isinstance(mm, (nn.Linear, Int4Linear))))
        m8 = self._model()
        apply_qat_by_name(m8, QATPolicy(include=('',), exclude=(), bits=8))
        self.assertTrue(any(isinstance(mm, Int8Linear) for mm in m8.modules()))

    def test_invalid_bits(self):
        with self.assertRaises(ValueError):
            QATPolicy(bits=6)

    def test_apply_int4_qat_by_name_default_policy(self):
        m = self._model()
        apply_int4_qat_by_name(m, QATPolicy(include=('',), exclude=()))
        self.assertTrue(any(isinstance(mm, Int4Linear) for mm in m.modules()))

    def test_summary_counts_int4(self):
        m = self._model()
        apply_qat_by_name(m, QATPolicy(include=('',), exclude=(), bits=4))
        s = qat_summary(m)
        self.assertEqual(s['quant_layers'], 2)
        self.assertEqual(s['int4_layers'], 2)
        self.assertEqual(s['int8_layers'], 0)
        self.assertEqual(s['quant_params'], s['int8_params'])
        self.assertGreater(s['ratio'], 0.99)

    def test_router_skipped(self):
        m = nn.Sequential(nn.Linear(64, 64))
        m.gate = nn.Linear(64, 64)
        n = apply_qat_by_name(m, QATPolicy(include=('',), exclude=(), bits=4))
        self.assertEqual(n, 1)
        self.assertIsInstance(m.gate, nn.Linear)
        self.assertNotIsInstance(m.gate, Int4Linear)

    def test_group_size_threaded_to_layers(self):
        m = nn.Sequential(nn.Linear(64, 128), nn.Linear(128, 64))
        apply_qat_by_name(m, QATPolicy(include=('',), exclude=(), bits=4,
                                       force_int8=True, int4_group_size=64))
        m.to(**_dev(torch.bfloat16))
        layers = [l for l in m.modules() if isinstance(l, Int4Linear)]
        self.assertEqual(len(layers), 2)
        self.assertTrue(all(l.group_size == 64 for l in layers))
        # Only on freeze does the scale become `[out, in // group]`: in=64, group=64 -> one per row.
        layers[0].freeze()
        self.assertEqual(tuple(layers[0].weight_scale.shape), (128, 1))


class TestInt4PairFusion(unittest.TestCase):
    '''The gate/up int4 projections of an MoE expert fuse into one GEMM.'''

    def _layers(self, in_features=256, out_features=512, group_size=None, seed=0):
        torch.manual_seed(seed)
        gate = nn.Linear(in_features, out_features, bias=False, **_dev(torch.bfloat16))
        up = nn.Linear(in_features, out_features, bias=False, **_dev(torch.bfloat16))
        g = Int4Linear.from_linear(gate, force_int4=True, group_size=group_size)
        u = Int4Linear.from_linear(up, force_int4=True, group_size=group_size)
        return g.to(**_dev(torch.bfloat16)), u.to(**_dev(torch.bfloat16))

    def test_fused_matches_two_gemms(self):
        g, u = self._layers()
        torch.manual_seed(1)
        x = torch.randn(32, 256, **_dev(torch.bfloat16))
        gate_ref = g(x)
        up_ref = u(x)
        gate, up = fused_gate_up_int4(g, u, x)
        self.assertEqual(tuple(gate.shape), (32, 512))
        self.assertLess(_rel_err(gate, gate_ref), 1e-6)
        self.assertLess(_rel_err(up, up_ref), 1e-6)

    def test_fused_matches_two_gemms_group_wise(self):
        g, u = self._layers(group_size=64)
        torch.manual_seed(2)
        x = torch.randn(16, 256, **_dev(torch.bfloat16))
        gate_ref, up_ref = g(x), u(x)
        gate, up = fused_gate_up_int4(g, u, x)
        self.assertLess(_rel_err(gate, gate_ref), 1e-6)
        self.assertLess(_rel_err(up, up_ref), 1e-6)

    def test_frozen_pair_uses_packed_weights(self):
        g, u = self._layers()
        g.freeze()
        u.freeze()
        torch.manual_seed(3)
        x = torch.randn(2048, 256, **_dev(torch.bfloat16))
        gate_ref, up_ref = g(x), u(x)
        gate, up = fused_gate_up_int4(g, u, x)
        self.assertLess(_rel_err(gate, gate_ref), 1e-6)
        self.assertLess(_rel_err(up, up_ref), 1e-6)

    def test_pair_enabled_requires_matching_group_size(self):
        g_same, u_same = self._layers()
        self.assertTrue(int4_pair_enabled(g_same, u_same))
        g64, _ = self._layers(group_size=64)
        _, u_chan = self._layers()
        self.assertFalse(int4_pair_enabled(g64, u_chan))  # group mismatch

    def test_pair_enabled_rejects_mixed_layers(self):
        g, u = self._layers()
        u8 = Int8Linear.from_linear(
            nn.Linear(256, 512, bias=False, **_dev(torch.bfloat16)), force_int8=True)
        self.assertFalse(int4_pair_enabled(g, u8))  # int4 + int8 is not allowed
        plain = nn.Linear(256, 512, bias=False, **_dev(torch.bfloat16))
        self.assertFalse(int4_pair_enabled(g, plain))


class TestMoEInt4Experts(unittest.TestCase):
    '''Under int4 QAT the experts of `codon.block.moe.MoE` take the 'gate/up in one GEMM' path.'''

    def _moe(self):
        from codon.block.moe import MoE
        torch.manual_seed(0)
        moe = MoE(model_dim=64, top_k=2, num_experts=4, num_shared_experts=1,
                  use_gate=True, hidden_features=128).to(**_dev(torch.bfloat16))
        ref = MoE(model_dim=64, top_k=2, num_experts=4, num_shared_experts=1,
                  use_gate=True, hidden_features=128).to(**_dev(torch.bfloat16))
        ref.load_state_dict(moe.state_dict())
        return moe, ref

    def test_expert_fusion_taken_and_close(self):
        import codon.qat as qat_pkg

        moe, ref = self._moe()
        # MoE expert names are `experts.<i>.gate_proj` with no 'ffn', so replace explicitly here.
        for expert in moe.experts:
            expert.gate_proj = Int4Linear.from_linear(
                expert.gate_proj, force_int4=True, group_size=64)
            expert.up_proj = Int4Linear.from_linear(
                expert.up_proj, force_int4=True, group_size=64)
        for expert in moe.experts:
            self.assertTrue(int4_pair_enabled(expert.gate_proj, expert.up_proj))
        calls = []
        original = qat_pkg.fused_gate_up_int4

        def traced(gate_proj, up_proj, x):
            calls.append(x.shape)
            return original(gate_proj, up_proj, x)

        qat_pkg.fused_gate_up_int4 = traced
        try:
            torch.manual_seed(1)
            x = torch.randn(2, 64, 64, **_dev(torch.bfloat16))
            out = moe(x.reshape(-1, 64)).output
        finally:
            qat_pkg.fused_gate_up_int4 = original
        self.assertGreater(len(calls), 0, 'the gate/up of int4 experts did not take the fused path')
        ref_out = ref(x.reshape(-1, 64)).output
        self.assertLess(_rel_err(out, ref_out), 0.25)
        cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0)
        self.assertGreater(cos.item(), 0.95)


if __name__ == '__main__':
    unittest.main()
