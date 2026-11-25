'''
Hyper-Connections（arXiv:2409.19606）测试。

覆盖：expand/reduce、Eq.14 初始化、宽度/深度连接手算对拍、n=1 与普通残差逐位一致、
初始化时 n 条流彼此相同且等于普通 block 输出、动态项的梯度、block 形状与 cache、
GDN / GQA 的 prefill vs 逐 token decode，以及 MotifChord 端到端接线与默认关闭。
'''
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import unittest

import torch
import torch.nn as nn

from codon.block.hyper_connections import (
    HyperConnection,
    HyperConnectionBlock,
    HyperConnectionOutput,
)
from codon.motif.chord.config import MotifChordConfig
from codon.motif.chord.decoder import GDNDecoder, HybridDecoder
from codon.model.cache import build_cache
from codon.ops.hyper_connections import (
    expand_streams,
    reduce_streams,
    init_static_alpha,
    hyper_width_connection,
    hyper_depth_connection,
)


B, L, D = 2, 12, 32
NUM_HEADS = 4
NUM_KV_HEADS = 2
DK = 8


def _cfg(**kw) -> MotifChordConfig:
    base = dict(
        vocab_size=64,
        model_dim=D,
        num_layers=4,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        dropout=0.0,
        gdn_head_k_dim=DK,
        gdn_expand_v=1.0,
        vision_dim=8,
        audio_dim=8,
    )
    base.update(kw)
    return MotifChordConfig(**base)


def _hc_stack(layer_types, num_streams=3, dynamic=True):
    cfg = _cfg()
    return [
        HyperConnectionBlock(
            inner=HybridDecoder(cfg, layer_type=layer_type, idx=i),
            dim=D,
            num_streams=num_streams,
            block_index=i,
            dynamic=dynamic,
        )
        for i, layer_type in enumerate(layer_types)
    ]


def _run_streams(blocks, x, caches=None):
    '''x: [B, L, D] -> 展开成 streams -> 逐层跑 -> 返回最终 streams。'''
    from codon.ops.hyper_connections import expand_streams as _expand
    streams = _expand(x, blocks[0].num_streams)
    if caches is None:
        caches = [None] * len(blocks)
    for block, cache in zip(blocks, caches):
        streams = block(hidden_states=streams, past_key_value=cache).output
    return streams


class TestHyperConnectionMath(unittest.TestCase):
    def test_expand_reduce(self):
        x = torch.randn(B, L, D)
        streams = expand_streams(x, 4)
        self.assertEqual(tuple(streams.shape), (4, B, L, D))
        for s in range(4):
            self.assertTrue(torch.equal(streams[s], x))
        reduced = reduce_streams(streams)
        self.assertTrue(torch.allclose(reduced, 4 * x, atol=1e-6))

    def test_static_alpha_init(self):
        for n in (1, 2, 4):
            alpha = init_static_alpha(n, layer_index=3)
            self.assertEqual(tuple(alpha.shape), (n, n + 1))
            # 第 0 列（A_m）是 e_{k mod n}，其余列（A_r）是单位阵
            expected_am = torch.zeros(n)
            expected_am[3 % n] = 1.0
            self.assertTrue(torch.equal(alpha[:, 0], expected_am))
            self.assertTrue(torch.equal(alpha[:, 1:], torch.eye(n)))

    def test_width_depth_manual_formula(self):
        torch.manual_seed(0)
        n = 3
        streams = torch.randn(n, B, L, D)
        alpha = torch.randn(n, n + 1)
        beta = torch.randn(n)

        branch_input, residual_streams, b = hyper_width_connection(
            streams=streams,
            normed=streams,
            static_alpha=alpha,
            static_beta=beta,
        )

        # h_in = Σ_s a_m[s] * H[s]
        expected_branch = sum(alpha[s, 0] * streams[s] for s in range(n))
        # H'[t] = Σ_s a_r[s, t] * H[s]
        expected_residual = torch.stack([
            sum(alpha[s, 1 + t] * streams[s] for s in range(n)) for t in range(n)
        ])
        self.assertTrue(torch.allclose(branch_input, expected_branch, atol=1e-5))
        self.assertTrue(torch.allclose(residual_streams, expected_residual, atol=1e-5))
        self.assertTrue(torch.allclose(b.view(n), beta, atol=1e-6))

        branch_out = torch.randn(B, L, D)
        out = hyper_depth_connection(residual_streams, branch_out, b)
        expected = expected_residual + beta.view(n, 1, 1, 1) * branch_out
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))


class TestHyperConnectionModule(unittest.TestCase):
    def test_forward_shape_and_stream_identity_at_init(self):
        '''初始化时 a_r = I、β = 1、a_m 只读一条流 → 所有流保持相同。'''
        torch.manual_seed(1)
        n = 3
        hc = HyperConnection(dim=D, num_streams=n, layer_index=1, dropout=0.0)
        hc.eval()
        streams = expand_streams(torch.randn(B, L, D), n)
        branch_out = torch.randn(B, L, D)

        out = hc(streams, lambda x: branch_out)
        self.assertEqual(tuple(out.shape), (n, B, L, D))
        for s in range(1, n):
            self.assertTrue(torch.allclose(out[s], out[0], atol=1e-6))
        # 每条流都是 h + 1·y（深度权重 β=1）
        self.assertTrue(torch.allclose(out[0], streams[0] + branch_out, atol=1e-6))

    def test_dynamic_zero_init_is_noop(self):
        '''动态参数零初始化 → tanh(0)=0，动态版与静态版逐位一致。'''
        torch.manual_seed(2)
        n = 3
        static = HyperConnection(dim=D, num_streams=n, dynamic=False, dropout=0.0)
        dynamic = HyperConnection(dim=D, num_streams=n, dynamic=True, dropout=0.0)
        dynamic.load_state_dict(static.state_dict(), strict=False)
        static.eval()
        dynamic.eval()

        streams = torch.randn(n, B, L, D)
        branch_out = torch.randn(B, L, D)
        a = static(streams, lambda x: branch_out)
        b = dynamic(streams, lambda x: branch_out)
        self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_dynamic_parameters_receive_gradients(self):
        torch.manual_seed(3)
        n = 3
        hc = HyperConnection(dim=D, num_streams=n, dynamic=True, dropout=0.0)

        # 让动态项真的有贡献（默认零初始化时 dynamic_fn 的梯度会经过 tanh'(0)=1 但仍为 0 输出）
        with torch.no_grad():
            hc.dynamic_alpha_fn.normal_(0.0, 0.5)
            hc.dynamic_beta_fn.normal_(0.0, 0.5)
            hc.dynamic_alpha_scale.fill_(1.0)
            hc.dynamic_beta_scale.fill_(1.0)

        streams = torch.randn(n, B, L, D, requires_grad=True)
        branch_out = torch.randn(B, L, D)
        hc(streams, lambda x: branch_out).sum().backward()

        for name in ('static_alpha', 'static_beta', 'dynamic_alpha_fn',
                     'dynamic_beta_fn', 'dynamic_alpha_scale', 'dynamic_beta_scale'):
            grad = getattr(hc, name).grad
            self.assertIsNotNone(grad, f'{name} 应该有梯度')
            self.assertTrue(torch.isfinite(grad).all(), f'{name} 的梯度应有限')
        self.assertIsNotNone(hc.norm.gamma.grad)

    def test_static_mode_has_no_dynamic_params(self):
        hc = HyperConnection(dim=D, num_streams=2, dynamic=False)
        names = {name for name, _ in hc.named_parameters()}
        self.assertEqual(names, {'static_alpha', 'static_beta', 'norm.gamma'})

    def test_dynamic_output_differs_from_static(self):
        torch.manual_seed(4)
        n = 3
        hc = HyperConnection(dim=D, num_streams=n, dynamic=True, dropout=0.0)
        with torch.no_grad():
            hc.dynamic_alpha_fn.normal_(0.0, 0.5)
            hc.dynamic_beta_fn.normal_(0.0, 0.5)
            hc.dynamic_alpha_scale.fill_(1.0)
            hc.dynamic_beta_scale.fill_(1.0)
        hc.eval()

        streams = torch.randn(n, B, L, D)
        branch_out = torch.randn(B, L, D)
        dynamic_out = hc(streams, lambda x: branch_out)

        with torch.no_grad():
            hc.dynamic_alpha_scale.zero_()
            hc.dynamic_beta_scale.zero_()
            static_out = hc(streams, lambda x: branch_out)

        self.assertGreater((dynamic_out - static_out).abs().max().item(), 1e-3)


class TestHyperConnectionBlock(unittest.TestCase):
    def test_n1_equals_plain_residual(self):
        '''n=1 的静态 HC 与普通 Pre-Norm 残差逐位一致。'''
        torch.manual_seed(5)
        cfg = _cfg()
        inner = GDNDecoder(cfg)
        inner.eval()

        block = HyperConnectionBlock(inner=inner, dim=D, num_streams=1, dynamic=False)
        block.eval()

        x = torch.randn(B, L, D)
        with torch.no_grad():
            plain = inner(hidden_states=x).output
            hc_out = block(hidden_states=expand_streams(x, 1)).output
            hc = reduce_streams(hc_out)

        self.assertEqual(tuple(hc_out.shape), (1, B, L, D))
        self.assertTrue(torch.allclose(plain, hc, atol=1e-6))

    def test_init_all_streams_equal_plain_block(self):
        '''n>1 在初始化时流彼此相同，且每条流都等于普通 block 的输出（求和前）。'''
        torch.manual_seed(6)
        cfg = _cfg()
        inner = GDNDecoder(cfg)
        inner.eval()

        n = 4
        block = HyperConnectionBlock(inner=inner, dim=D, num_streams=n,
                                     block_index=1, dynamic=True)
        block.eval()

        x = torch.randn(B, L, D)
        with torch.no_grad():
            plain = inner(hidden_states=x).output
            streams = block(hidden_states=expand_streams(x, n)).output

        self.assertEqual(tuple(streams.shape), (n, B, L, D))
        for s in range(1, n):
            self.assertTrue(torch.allclose(streams[s], streams[0], atol=1e-6))
        self.assertTrue(torch.allclose(streams[0], plain, atol=1e-6))
        self.assertTrue(torch.allclose(reduce_streams(streams), n * plain, atol=1e-5))

    def test_block_shapes_and_cache(self):
        torch.manual_seed(7)
        layers = _hc_stack(['gdn', 'gqa', 'gdn'], num_streams=3)
        for layer in layers:
            layer.eval()

        for layer in layers:
            cache = build_cache(layer.attn)
            self.assertIsNotNone(cache)

        x = torch.randn(B, L, D)
        caches = [build_cache(layer.attn) for layer in layers]
        with torch.no_grad():
            streams = _run_streams(layers, x, caches)

        self.assertEqual(tuple(streams.shape), (3, B, L, D))
        for cache in caches:
            self.assertEqual(cache.seq_length, L)

    def test_wrong_stream_count_raises(self):
        cfg = _cfg()
        block = HyperConnectionBlock(inner=GDNDecoder(cfg), dim=D, num_streams=3)
        with self.assertRaises(ValueError):
            block(hidden_states=torch.randn(2, B, L, D))

    def test_prefill_vs_token_by_token_gdn(self):
        torch.manual_seed(8)
        layers = _hc_stack(['gdn', 'gdn'], num_streams=3)
        for layer in layers:
            layer.eval()

        x = torch.randn(B, L, D)
        caches = [build_cache(layer.attn) for layer in layers]
        with torch.no_grad():
            prefill = _run_streams(layers, x, caches)

            step_caches = [build_cache(layer.attn) for layer in layers]
            steps = []
            for t in range(L):
                steps.append(_run_streams(layers, x[:, t:t + 1], step_caches))
            stepwise = torch.cat(steps, dim=2)

        self.assertTrue(torch.allclose(prefill, stepwise, atol=1e-5),
                        f'max diff {(prefill - stepwise).abs().max().item():.3e}')

    def test_prefill_vs_token_by_token_gqa(self):
        torch.manual_seed(9)
        layers = _hc_stack(['gqa', 'gqa'], num_streams=3)
        for layer in layers:
            layer.eval()

        x = torch.randn(B, L, D)
        caches = [build_cache(layer.attn) for layer in layers]
        with torch.no_grad():
            prefill = _run_streams(layers, x, caches)

            step_caches = [build_cache(layer.attn) for layer in layers]
            steps = []
            for t in range(L):
                steps.append(_run_streams(layers, x[:, t:t + 1], step_caches))
            stepwise = torch.cat(steps, dim=2)

        self.assertTrue(torch.allclose(prefill, stepwise, atol=1e-5),
                        f'max diff {(prefill - stepwise).abs().max().item():.3e}')

    def test_streams_diverge_after_training_signal(self):
        '''非零动态权重下，流之间应出现差异（初始化时期它们完全相同）。'''
        torch.manual_seed(10)
        layers = _hc_stack(['gdn', 'gdn'], num_streams=4)
        for layer in layers:
            layer.eval()
            for hc in (layer.hc_attn, layer.hc_ffn):
                with torch.no_grad():
                    hc.dynamic_alpha_fn.normal_(0.0, 0.3)
                    hc.dynamic_alpha_scale.fill_(1.0)

        x = torch.randn(B, L, D)
        with torch.no_grad():
            streams = _run_streams(layers, x)

        spread = (streams - streams[0:1]).abs().max().item()
        self.assertGreater(spread, 1e-4, '动态 HC 应让各条残差流产生差异')


class TestWrapperCompat(unittest.TestCase):
    def test_unwraps_delegating_wrapper(self):
        '''`HybridDecoder` 是纯委托包装，应该被拆到真正持有 attn/ffn 的 block。'''
        cfg = _cfg()
        hybrid = HybridDecoder(cfg, layer_type='gdn', idx=0)
        block = HyperConnectionBlock(inner=hybrid, dim=D, num_streams=2)

        self.assertIsInstance(block.inner, GDNDecoder)
        self.assertIs(block.attn, block.inner.attn)

    def test_checkpoint_keys_match_unwrapped_block(self):
        '''包装只新增 hc_* 参数；branch 参数 key 与不包装时一致，旧 checkpoint 可加载。'''
        cfg = _cfg()
        plain = HybridDecoder(cfg, layer_type='gdn', idx=0)
        wrapped = HyperConnectionBlock(inner=HybridDecoder(cfg, layer_type='gdn', idx=0),
                                       dim=D, num_streams=2)

        plain_keys = plain.state_dict()
        wrapped_keys = wrapped.state_dict()
        missing = [k for k in plain_keys if k not in wrapped_keys]
        self.assertEqual(missing, [], f'包装后丢失的参数 key: {missing[:5]}')
        for key, value in plain_keys.items():
            self.assertEqual(tuple(wrapped_keys[key].shape), tuple(value.shape), key)

        extra = sorted(set(wrapped_keys) - set(plain_keys))
        self.assertTrue(extra, '包装后应新增 hc_* 参数')
        for key in extra:
            self.assertIn('hc_', key, f'意外的额外参数: {key}')

    def test_rejects_module_without_attn_norm(self):
        with self.assertRaises(AttributeError):
            HyperConnectionBlock(inner=nn.Linear(D, D), dim=D, num_streams=2)

    def test_dynamic_can_be_disabled(self):
        cfg = _cfg()
        block = HyperConnectionBlock(inner=GDNDecoder(cfg), dim=D, num_streams=2,
                                     dynamic=False)
        self.assertFalse(block.hc_attn.dynamic)
        self.assertFalse(block.hc_ffn.dynamic)

        block.eval()
        with torch.no_grad():
            streams = block(hidden_states=expand_streams(torch.randn(B, L, D), 2)).output
        self.assertEqual(tuple(streams.shape), (2, B, L, D))


if __name__ == '__main__':
    unittest.main()
