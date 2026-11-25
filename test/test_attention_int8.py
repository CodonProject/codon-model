'''
GQA / MHA 的 INT8（W8A8 QAT）投影：接线、数值、梯度、缓存、冻结、策略。

注意 `Int8Linear` 的形状启发式：`out_features < 256`（GQA 的 k/v 投影就是这种）
或 `in_features % 16 != 0` 时自动走 bf16 快路径，因为量化开销大于 GEMM 收益
（见 `codon/block/int8_linear.py::int8_fast_path_enabled` 里的实测）。
'''

import sys, os, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from codon.block.attention.mha import MultiHeadAttention
from codon.block.int8_linear import (
    Int8Linear,
    QATPolicy,
    apply_int8_qat_by_name,
    int8_fast_path_enabled,
    qat_summary,
)
from codon.model.cache import build_cache

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DT = torch.bfloat16


def _layer(qat='none', seed=0, hidden=256, num_heads=4, num_kv_heads=4, **kwargs):
    torch.manual_seed(seed)
    model = MultiHeadAttention(
        hidden_size=hidden,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        use_qk_norm=True,
        use_gate=True,
        bias=False,
        dropout=0.0,
        is_causal=True,
        qat=qat,
        **kwargs,
    )
    return model.to(device=DEV, dtype=DT)


def _cos(a, b):
    return float(torch.nn.functional.cosine_similarity(
        a.detach().float().flatten(), b.detach().float().flatten(), dim=0))


class TestWiring(unittest.TestCase):
    def test_attn_mode_replaces_four_projections(self):
        model = _layer('attn')
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            self.assertIsInstance(getattr(model, name), Int8Linear, name)
        self.assertEqual(model.int8_projections, ('q_proj', 'k_proj', 'v_proj', 'o_proj'))
        self.assertNotIsInstance(model.g_proj, Int8Linear)   # sigmoid 门保持高精度
        self.assertIsInstance(model.q_norm, torch.nn.RMSNorm)
        self.assertIsInstance(model.k_norm, torch.nn.RMSNorm)

    def test_qkv_and_output_modes(self):
        qkv = _layer('qkv')
        self.assertIsInstance(qkv.q_proj, Int8Linear)
        self.assertNotIsInstance(qkv.o_proj, Int8Linear)
        out = _layer('output')
        self.assertNotIsInstance(out.q_proj, Int8Linear)
        self.assertIsInstance(out.o_proj, Int8Linear)
        self.assertEqual(out.int8_projections, ('o_proj',))

    def test_default_keeps_everything_high_precision(self):
        model = _layer('none')
        self.assertFalse(any(isinstance(m, Int8Linear) for m in model.modules()))
        self.assertEqual(model.int8_projections, ())
        self.assertEqual(qat_summary(model)['int8_layers'], 0)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            _layer('bogus')

    def test_summary_counts_only_projections(self):
        summary = qat_summary(_layer('attn'))
        self.assertEqual(summary['int8_layers'], 4)
        self.assertGreater(summary['ratio'], 0.5)
        self.assertLess(summary['ratio'], 1.0)

    def test_state_dict_keys_match_plain_layer(self):
        plain, quant = _layer('none'), _layer('attn')
        plain_keys = set(plain.state_dict().keys())
        quant_keys = set(quant.state_dict().keys())
        self.assertEqual(plain_keys, quant_keys)          # int8 buffer 不持久化
        quant.load_state_dict(plain.state_dict(), strict=True)


class TestFastPathHeuristic(unittest.TestCase):
    def test_thresholds(self):
        self.assertTrue(int8_fast_path_enabled(768, 768))
        self.assertTrue(int8_fast_path_enabled(768, 3072))
        self.assertFalse(int8_fast_path_enabled(768, 192))   # GQA k/v 投影：量化不划算
        self.assertFalse(int8_fast_path_enabled(100, 768))   # K 不对齐 → kernel 不可用

    def test_narrow_layer_falls_back_to_full_precision(self):
        layer = Int8Linear(96, 24, bias=False).to(device=DEV, dtype=DT)
        x = torch.randn(8, 5, 96, device=DEV, dtype=DT)
        expected = torch.nn.functional.linear(x, layer.weight)
        self.assertTrue(torch.equal(layer(x), expected))

    def test_force_int8_keeps_narrow_layer_quantized(self):
        layer = Int8Linear(96, 24, bias=False, force_int8=True).to(device=DEV, dtype=DT)
        x = torch.randn(64, 96, device=DEV, dtype=DT)
        out = layer(x)
        reference = torch.nn.functional.linear(x, layer.weight)
        self.assertTrue(torch.isfinite(out).all())
        rel = float((out.float() - reference.float()).norm() / reference.float().norm())
        self.assertLess(rel, 0.1)


class TestNumerics(unittest.TestCase):
    def setUp(self):
        self.base = _layer('none')
        self.x = torch.randn(2, 32, 256, device=DEV, dtype=DT)

    def _quantised(self, mode):
        model = _layer(mode)
        model.load_state_dict(self.base.state_dict(), strict=True)
        return model

    def test_forward_close_to_bf16(self):
        expected = self.base(self.x).output.float()
        for mode, max_rel in (('output', 0.03), ('qkv', 0.05), ('attn', 0.05)):
            got = self._quantised(mode)(self.x).output.float()
            rel = float((got - expected).norm() / expected.norm())
            self.assertLess(rel, max_rel, f"{mode}: rel={rel:.4f}")
            self.assertGreater(_cos(got, expected), 0.995, mode)

    def test_fp32_inputs_work(self):
        model = _layer('attn').float()
        x = torch.randn(2, 16, 256, device=DEV, dtype=torch.float32)
        out = model(x).output
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

    def test_gradients_reach_int8_weights(self):
        quant = self._quantised('attn')
        xb = self.x.clone().requires_grad_(True)
        xq = self.x.clone().requires_grad_(True)
        self.base.zero_grad(set_to_none=True)
        quant.zero_grad(set_to_none=True)
        self.base(xb).output.float().pow(2).mean().backward()
        quant(xq).output.float().pow(2).mean().backward()

        for name in ('q_proj.weight', 'o_proj.weight'):
            gb = self.base.get_parameter(name).grad
            gq = quant.get_parameter(name).grad
            self.assertIsNotNone(gq, name)
            self.assertTrue(torch.isfinite(gq).all(), name)
            self.assertGreater(_cos(gb, gq), 0.99, name)
        self.assertGreater(_cos(xb.grad, xq.grad), 0.99)      # STE 的 dx 依旧正确

    def test_gate_and_norm_have_gradients(self):
        model = self._quantised('attn')
        model(self.x).output.float().pow(2).mean().backward()
        for name in ('g_proj.weight', 'q_norm.weight', 'k_norm.weight'):
            grad = model.get_parameter(name).grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)

    def test_building_int8_layer_does_not_consume_rng(self):
        torch.manual_seed(1234)
        _layer('none')
        after_plain = torch.randn(4)
        torch.manual_seed(1234)
        _layer('attn')
        after_quant = torch.randn(4)
        self.assertTrue(torch.equal(after_plain, after_quant))


class TestCacheAndFreeze(unittest.TestCase):
    def setUp(self):
        self.model = _layer('attn')
        self.x = torch.randn(2, 24, 256, device=DEV, dtype=DT)

    def test_prefill_then_decode_matches_full_forward(self):
        cache = build_cache(self.model)
        prefill = self.model(self.x, past_key_value=cache).output
        token = torch.randn(2, 1, 256, device=DEV, dtype=DT)
        step = self.model(token, past_key_value=cache).output

        full_cache = build_cache(self.model)
        full = self.model(torch.cat([self.x, token], dim=1), past_key_value=full_cache).output
        self.assertEqual(cache.seq_length, 25)
        self.assertLess(float((step[:, -1].float() - full[:, -1].float()).abs().max()), 1e-3)

    def test_token_by_token_matches_full_forward(self):
        full = self.model(self.x).output
        cache = build_cache(self.model)
        outs = []
        for t in range(self.x.shape[1]):
            outs.append(self.model(self.x[:, t:t + 1], past_key_value=cache).output)
        stepped = torch.cat(outs, dim=1)
        self.assertLess(float((stepped.float() - full.float()).abs().max()), 1e-3)

    def test_freeze_is_bit_identical_and_stops_weight_grads(self):
        model = _layer('attn')
        x = self.x
        before = model(x).output.float()
        for module in model.modules():
            if isinstance(module, Int8Linear):
                module.force_int8 = True      # 小 M 默认退 bf16，这里比对 int8 路径
                module.freeze()
        after = model(x).output.float()
        self.assertLess(float((before - after).abs().max()), 1e-6)

        later = model(torch.randn_like(x)).output
        later.float().pow(2).mean().backward()
        for name in ('q_proj.weight', 'o_proj.weight'):
            self.assertIsNone(model.get_parameter(name).grad, name)

    def test_unfreeze_restores_qat(self):
        model = _layer('attn')
        reference = model(self.x).output.float()
        for module in model.modules():
            if isinstance(module, Int8Linear):
                module.freeze().unfreeze()
        self.assertLess(float((model(self.x).output.float() - reference).abs().max()), 1e-6)


class TestPolicy(unittest.TestCase):
    def test_attention_policy_selects_projections_only(self):
        policy = QATPolicy.attention()
        self.assertTrue(policy.should_quantize('blocks.0.attn.q_proj'))
        self.assertTrue(policy.should_quantize('layers.3.self_attn.o_proj'))
        self.assertFalse(policy.should_quantize('blocks.0.attn.g_proj'))
        self.assertFalse(policy.should_quantize('blocks.0.ffn.moe.experts.0.fc1'))
        self.assertFalse(policy.should_quantize('blocks.0.ffn.moe.gate'))

    def test_combined_policy_selects_ffn_and_attention(self):
        policy = QATPolicy.ffn_and_attention()
        self.assertTrue(policy.should_quantize('blocks.0.attn.q_proj'))
        self.assertTrue(policy.should_quantize('blocks.0.ffn.moe.experts.0.fc1'))
        self.assertFalse(policy.should_quantize('blocks.0.ffn.moe.gate'))

    def test_apply_policy_to_existing_layer(self):
        # 路径里要出现 `attn`，这也是 decoder 里实际的布局（`...decoder.0.attn.q_proj`）
        class Wrapper(torch.nn.Module):
            def __init__(self, attn):
                super().__init__()
                self.attn = attn

        model = Wrapper(_layer('none'))
        replaced = apply_int8_qat_by_name(model, QATPolicy.attention())
        self.assertEqual(replaced, 4)
        self.assertEqual(apply_int8_qat_by_name(model, QATPolicy.attention()), 0)  # 幂等

    def test_bare_attention_needs_the_constructor_flag(self):
        # 单独一个 MultiHeadAttention 时路径里没有 `attn`，策略匹配不到——用 ctor 的 qat=
        bare = _layer('none')
        self.assertEqual(apply_int8_qat_by_name(bare, QATPolicy.attention()), 0)
        self.assertEqual(len(_layer('attn').int8_projections), 4)


class TestNarrowGqaProjections(unittest.TestCase):
    def test_small_kv_projections_stay_accurate(self):
        # num_kv_heads=1, head_dim=64 → kv_dim=64 < 256，k/v 走 bf16 快路径。
        base = _layer('none', num_kv_heads=1)
        model = _layer('attn', num_kv_heads=1)
        model.load_state_dict(base.state_dict(), strict=True)
        self.assertIsInstance(model.k_proj, Int8Linear)          # 模块类型仍是 int8
        x = torch.randn(2, 16, 256, device=DEV, dtype=DT)
        expected = base(x).output.float()
        got = model(x).output.float()
        # q/o 仍是 int8，所以不是逐位相等，但 k/v 不引入额外误差
        self.assertGreater(_cos(got, expected), 0.995)


if __name__ == '__main__':
    unittest.main(verbosity=2)
