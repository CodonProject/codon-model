import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from codon.qat import (
    Int8Linear,
    QATPolicy,
    apply_int8_qat_by_name,
    qat_summary,
)
from codon.exp.block.hyper_lastest import HyperStack


def _small(**kwargs):
    base = dict(
        dim=32,
        num_heads=4,
        num_kv_heads=2,
        num_streams=2,
        num_kda=1,
        kda_head_k_dim=8,
        kda_expand_v=1.0,
        moe_top_k=1,
        moe_num_experts=4,
        moe_num_shared_experts=0,
        moe_use_aux_loss=True,
        moe_use_gate=False,
        dropout=0.0,
    )
    base.update(kwargs)
    return base


def _stack(qat='none', blocks=3, seed=0, **kwargs):
    torch.manual_seed(seed)
    return HyperStack(num_blocks=blocks, qat=qat, **_small(**kwargs))


def _rel_err(a, b):
    a = a.float()
    b = b.float()
    return (a - b).norm().item() / b.norm().clamp_min(1e-8).item()


def _force_int8(module):
    '''Force every `Int8Linear` onto the int8 GEMM.

    In a `dim=32` stack no layer satisfies `int8_fast_path_enabled` (`out_features >= 256`),
    so everything falls back to plain bf16; then before/after freeze naturally differ, and verifying freeze numerics requires
    forcing the int8 path.
    '''
    for m in module.modules():
        if isinstance(m, Int8Linear):
            m.force_int8 = True


class TestQATPolicy(unittest.TestCase):
    def test_default_policy_paths(self):
        p = QATPolicy()
        self.assertTrue(p.should_quantize('blocks.0.layers.0.inner.ffn.moe.experts.0.fc1'))
        self.assertTrue(p.should_quantize('blocks.2.layers.2.inner.ffn.mlp.gate_up_proj'))
        self.assertFalse(p.should_quantize('blocks.0.layers.0.inner.ffn.moe.gate'), 'router must stay bf16')
        self.assertFalse(p.should_quantize('blocks.0.layers.0.inner.attn.q_proj'))
        self.assertFalse(p.should_quantize('blocks.0.hc_attn.norm.weight'))
        self.assertFalse(p.should_quantize('blocks.0.layers.0.inner.v_res.none'))

    def test_all_policy_quantizes_attention(self):
        p = QATPolicy(include=('',), exclude=('router', 'v_res', 'hc_', 'lm_head'))
        self.assertTrue(p.should_quantize('blocks.0.layers.0.inner.attn.q_proj'))
        self.assertFalse(p.should_quantize('blocks.0.layers.0.inner.ffn.moe.gate'))


class TestQATWiring(unittest.TestCase):
    def test_ffn_only(self):
        stack = _stack(qat='ffn')
        cell = stack.blocks[0].layers[0].inner
        self.assertIsInstance(cell.ffn.moe.experts[0].fc1, Int8Linear)
        self.assertIsInstance(cell.ffn.moe.experts[0].fc2, Int8Linear)
        # Important parts stay bf16/fp32
        self.assertIsInstance(cell.ffn.moe.gate, nn.Linear)
        self.assertIsInstance(cell.attn.q_proj, nn.Linear)
        self.assertIsInstance(cell.attn_norm, nn.RMSNorm)
        # Int8 layers keep float master weights (QAT does not shrink parameters)
        self.assertEqual(cell.ffn.moe.experts[0].fc1.weight.dtype, torch.float32)

    def test_coda_dense_ffn_quantized(self):
        stack = _stack(qat='ffn')
        coda_cell = stack.blocks[-1].layers[-1].inner
        self.assertIsInstance(coda_cell.ffn.mlp.gate_up_proj, Int8Linear)
        self.assertIsInstance(coda_cell.ffn.mlp.down_proj, Int8Linear)

    def test_all_mode_quantizes_attention_but_not_router(self):
        stack = _stack(qat='all')
        cell = stack.blocks[1].layers[0].inner
        self.assertIsInstance(cell.attn.q_proj, Int8Linear)
        self.assertIsInstance(cell.ffn.moe.gate, nn.Linear)

    def test_attn_mode_quantizes_only_attention(self):
        stack = _stack(qat='attn')
        kda_cell = stack.blocks[0].layers[0].inner
        gqa_cell = stack.blocks[0].layers[-1].inner
        for cell in (kda_cell, gqa_cell):
            self.assertIsInstance(cell.attn.q_proj, Int8Linear)
            self.assertIsInstance(cell.attn.o_proj, Int8Linear)
            self.assertIsInstance(cell.ffn.moe.experts[0].fc1, nn.Linear)
        self.assertIsInstance(gqa_cell.attn.g_proj, nn.Linear)   # sigmoid gate stays high precision
        self.assertNotIsInstance(kda_cell.attn.o_norm, Int8Linear)  # KDA uses GatedRMSNorm

    def test_ffn_and_attn_mode_covers_both(self):
        stack = _stack(qat='ffn+attn')
        cell = stack.blocks[0].layers[0].inner
        self.assertIsInstance(cell.attn.q_proj, Int8Linear)
        self.assertIsInstance(cell.ffn.moe.experts[0].fc1, Int8Linear)
        self.assertIsInstance(cell.ffn.moe.gate, nn.Linear)

    def test_unknown_qat_mode_raises(self):
        with self.assertRaises(ValueError):
            _stack(qat='nope')

    def test_none_mode_has_no_int8(self):
        stack = _stack()
        n = sum(1 for m in stack.modules() if isinstance(m, Int8Linear))
        self.assertEqual(n, 0)
        self.assertEqual(stack.qat_summary()['int8_layers'], 0)

    def test_summary_reports_ratio(self):
        stack = _stack(qat='ffn')
        s = stack.qat_summary()
        self.assertGreater(s['int8_layers'], 0)
        self.assertGreater(s['int8_params'], 0)
        self.assertLess(s['ratio'], 1.0)
        self.assertGreater(s['ratio'], 0.5, 'the FFN should hold most parameters')

    def test_no_hc_or_vres_linear_inside_int8(self):
        stack = _stack(qat='ffn')
        for name, m in stack.named_modules():
            if isinstance(m, Int8Linear):
                self.assertNotIn('hc_', name)
                self.assertNotIn('v_res', name)


class TestQATNumerics(unittest.TestCase):
    def test_forward_close_to_bf16_stack(self):
        torch.manual_seed(0)
        ref = _stack().eval()
        torch.manual_seed(0)
        qat = _stack(qat='ffn').eval()
        x = torch.randn(2, 6, 32)
        with torch.no_grad():
            self.assertLess(_rel_err(qat(x).output, ref(x).output), 3e-2)

    def test_aux_loss_still_returned(self):
        stack = _stack(qat='ffn')
        stack.train()
        out = stack(torch.randn(2, 4, 32))
        self.assertIsNotNone(out.aux_loss)
        self.assertTrue(torch.isfinite(out.aux_loss))

    def test_gradients_reach_int8_and_bf16_parts(self):
        # top_k = num_experts means every expert is routed to, so gradients are defined
        stack = _stack(qat='ffn', moe_top_k=4)
        out = stack(torch.randn(2, 4, 32))
        (out.output.pow(2).mean() + (out.aux_loss or 0.0)).backward()

        cell = stack.blocks[0].layers[0].inner
        for p in cell.ffn.moe.experts[0].fc1.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        for p in cell.attn.parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
        # The router still gets a gradient
        self.assertIsNotNone(cell.ffn.moe.gate.weight.grad)

    def test_freeze_is_bit_identical(self):
        stack = _stack(qat='ffn')
        _force_int8(stack)
        stack.eval()
        x = torch.randn(2, 4, 32)
        with torch.no_grad():
            before = stack(x).output
            for m in stack.modules():
                if isinstance(m, Int8Linear):
                    m.freeze()
            after = stack(x).output
        self.assertLess(_rel_err(after, before), 1e-6)
        # After freezing weight.grad is no longer needed
        out = stack(x)
        out.output.pow(2).mean().backward()
        self.assertIsNone(stack.blocks[0].layers[0].inner.ffn.moe.experts[0].fc1.weight.grad)

    def test_decode_matches_prefill_with_qat(self):
        # top_k = num_experts removes argmax's discrete jumps; otherwise top-1 flips under
        # ~1e-6 quantisation noise, a different prefix length picks entirely different experts, and error reaches 1e-3.
        stack = _stack(qat='ffn', moe_top_k=4)
        stack.eval()
        x = torch.randn(2, 5, 32)
        with torch.no_grad():
            full = stack(x).output
            caches = stack.alloc_cache()
            prefix = stack(x[:, :3], past_key_values=caches)
            # Reuse the cache to decode the remaining 2 tokens
            outs = [prefix.output]
            for t in range(3, 5):
                step = stack(x[:, t : t + 1], past_key_values=caches)
                outs.append(step.output)
        got = torch.cat(outs, dim=1)
        self.assertLess((got - full).abs().max().item(), 1e-3)

    def test_apply_by_name_is_idempotent_safe(self):
        stack = _stack()
        pol = QATPolicy(include=('ffn',))
        n1 = apply_int8_qat_by_name(stack, pol)
        n2 = apply_int8_qat_by_name(stack, pol)
        self.assertGreater(n1, 0)
        self.assertEqual(n2, 0, 'already-quantised layers must not be replaced again')


if __name__ == '__main__':
    unittest.main(verbosity=2)
