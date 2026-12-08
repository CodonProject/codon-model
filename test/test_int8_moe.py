import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codon.qat import (  # noqa: E402
    Int8Linear,
    QATPolicy,
    apply_int8_qat_by_name,
    fused_gate_up,
    int8_pair_enabled,
)
from codon.block.moe import MoE  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DT = torch.bfloat16 if DEV == 'cuda' else torch.float32


def _cos(a, b):
    return F.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()


class TestFusedGateUp(unittest.TestCase):
    '''One int8 GEMM computes both gate/up projections (`_Int8MatmulPair`).'''

    def setUp(self):
        if DEV != 'cuda':
            self.skipTest('int8 GEMM requires CUDA')
        torch.manual_seed(0)
        self.gate = Int8Linear(64, 128, force_int8=True).to(DEV, DT)
        self.up = Int8Linear(64, 128, force_int8=True).to(DEV, DT)
        self.x = torch.randn(32, 64, device=DEV, dtype=DT)

    def test_matches_two_int8_linears(self):
        gate_ref, up_ref = self.gate(self.x), self.up(self.x)
        gate, up = fused_gate_up(self.gate, self.up, self.x)
        self.assertEqual(gate.dtype, DT)
        self.assertTrue(torch.equal(gate, gate_ref))
        self.assertTrue(torch.equal(up, up_ref))

    def test_multidim_input(self):
        x = self.x.reshape(4, 8, 64)
        gate, up = fused_gate_up(self.gate, self.up, x)
        self.assertEqual(gate.shape, (4, 8, 128))
        flat_gate, flat_up = fused_gate_up(self.gate, self.up, self.x)
        self.assertTrue(torch.equal(gate.reshape(32, 128), flat_gate))

    def test_bias_is_added(self):
        gate = Int8Linear(64, 128, bias=True, force_int8=True).to(DEV, DT)
        up = Int8Linear(64, 128, bias=True, force_int8=True).to(DEV, DT)
        with torch.no_grad():
            gate.bias.fill_(0.5)
            up.bias.fill_(-0.25)
        g, u = fused_gate_up(gate, up, self.x)
        self.assertTrue(torch.equal(g, gate(self.x)))
        self.assertTrue(torch.equal(u, up(self.x)))

    def test_gradients(self):
        x1 = self.x.clone().requires_grad_(True)
        x2 = self.x.clone().requires_grad_(True)
        (self.gate(x1) + 2.0 * self.up(x1)).sum().backward()
        g, u = fused_gate_up(self.gate, self.up, x2)
        (g + 2.0 * u).sum().backward()
        self.assertGreater(_cos(x2.grad, x1.grad), 0.99999)
        for layer in (self.gate, self.up):
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_frozen_matches_unfrozen(self):
        frozen_gate = Int8Linear(64, 128, force_int8=True).to(DEV, DT)
        frozen_up = Int8Linear(64, 128, force_int8=True).to(DEV, DT)
        frozen_gate.load_state_dict(self.gate.state_dict())
        frozen_up.load_state_dict(self.up.state_dict())
        gate_ref, up_ref = self.gate(self.x), self.up(self.x)
        frozen_gate.freeze()
        frozen_up.freeze()
        gate, up = fused_gate_up(frozen_gate, frozen_up, self.x)
        self.assertGreater(_cos(gate, gate_ref), 0.9999)
        self.assertGreater(_cos(up, up_ref), 0.9999)

    def test_narrow_layer_uses_bf16(self):
        gate = Int8Linear(32, 64).to(DEV, DT)          # out < 256 -> bf16 fast path
        up = Int8Linear(32, 64).to(DEV, DT)
        self.assertFalse(int8_pair_enabled(gate, up))
        self.assertTrue(int8_pair_enabled(self.gate, self.up))

    def test_frozen_small_rows_falls_back_to_bf16(self):
        '''With few rows (decode) frozen layers fall back to bf16 master, avoiding int8 launch overhead.'''
        frozen_gate = Int8Linear(64, 128, bias=True, force_int8=False).to(DEV, DT)
        frozen_up = Int8Linear(64, 128, bias=True, force_int8=False).to(DEV, DT)
        frozen_gate.load_state_dict(self.gate.state_dict())
        frozen_up.load_state_dict(self.up.state_dict())
        frozen_gate.freeze(); frozen_up.freeze()

        x_small = torch.randn(8, 64, device=DEV, dtype=DT)        # rows < 1024
        self.assertFalse(int8_pair_enabled(frozen_gate, frozen_up, rows=8))
        gate, up = fused_gate_up(frozen_gate, frozen_up, x_small)
        ref_gate = F.linear(x_small, frozen_gate.weight) + frozen_gate.bias
        ref_up = F.linear(x_small, frozen_up.weight) + frozen_up.bias
        self.assertTrue(torch.equal(gate, ref_gate))
        self.assertTrue(torch.equal(up, ref_up))
        # A single-layer forward also takes bf16
        self.assertTrue(torch.equal(frozen_gate(x_small), ref_gate))

        self.assertTrue(int8_pair_enabled(frozen_gate, frozen_up, rows=4096))
        x_big = torch.randn(4096, 64, device=DEV, dtype=DT)
        gate_big, up_big = fused_gate_up(frozen_gate, frozen_up, x_big)
        self.assertGreater(_cos(gate_big, F.linear(x_big, frozen_gate.weight)
                                + frozen_gate.bias), 0.999)


class TestMoEInt8(unittest.TestCase):
    '''After `qat='ffn'` MoE experts must really take int8 (they were once bypassed by the `torch.cat` path).'''

    def setUp(self):
        if DEV != 'cuda':
            self.skipTest('int8 GEMM requires CUDA')

    @staticmethod
    def _moe(seed=0, model_dim=128, hidden=256, top_k=2, num_experts=4):
        torch.manual_seed(seed)
        return MoE(model_dim=model_dim, top_k=top_k, num_experts=num_experts,
                   num_shared_experts=1, use_gate=True, hidden_features=hidden).to(DEV, DT)

    def _quantized(self, seed=0, **kwargs):
        moe = self._moe(seed=seed, **kwargs)
        holder = torch.nn.Module()
        holder.ffn = moe
        n = apply_int8_qat_by_name(holder, QATPolicy.ffn())
        return moe, n

    def test_experts_are_quantized_router_is_not(self):
        moe, n = self._quantized()
        self.assertGreater(n, 0)
        expert = moe.experts[0]
        self.assertIsInstance(expert.gate_proj, Int8Linear)
        self.assertIsInstance(expert.up_proj, Int8Linear)
        self.assertIsInstance(expert.down_proj, Int8Linear)
        self.assertNotIsInstance(moe.gate, Int8Linear)
        self.assertTrue(int8_pair_enabled(expert.gate_proj, expert.up_proj))

    def test_output_close_to_bf16(self):
        ref = self._moe(seed=0).eval()
        moe, _ = self._quantized(seed=0)
        moe.eval()
        x = torch.randn(2, 16, 128, device=DEV, dtype=DT)
        with torch.no_grad():
            y_ref = ref(x).output
            y_qat = moe(x).output
        self.assertGreater(_cos(y_qat, y_ref), 0.99)
        self.assertLess(((y_qat.float() - y_ref.float()).abs().mean()
                         / y_ref.float().abs().mean()).item(), 0.1)

    def test_gradients_flow(self):
        moe, _ = self._quantized()
        x = torch.randn(2, 16, 128, device=DEV, dtype=DT).requires_grad_(True)
        moe(x).output.float().pow(2).mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for layer in (moe.experts[0].gate_proj, moe.experts[0].up_proj,
                      moe.experts[0].down_proj):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_decode_dense_dispatch_matches_prefill(self):
        moe, _ = self._quantized(top_k=4)                 # all-expert routing avoids argmax flips
        moe.eval()
        x = torch.randn(1, 128, device=DEV, dtype=DT)
        with torch.no_grad():
            single = moe(x).output
            multi = moe(x.repeat(4, 1)).output[:1]
        self.assertTrue(torch.equal(single, multi))

    def test_frozen_matches_unfrozen(self):
        '''With large M frozen int8 matches QAT int8; with small M the frozen path falls back to bf16.'''
        moe, _ = self._quantized()
        moe.eval()
        frozen = self._quantized()[0].eval()
        frozen.load_state_dict(moe.state_dict())
        for m in frozen.modules():
            if isinstance(m, Int8Linear):
                m.force_int8 = True            # force int8, avoiding the small-M bf16 fallback
                m.freeze()
        x = torch.randn(2, 16, 128, device=DEV, dtype=DT)
        with torch.no_grad():
            self.assertGreater(_cos(frozen(x).output, moe(x).output), 0.999)


if __name__ == '__main__':
    unittest.main()
