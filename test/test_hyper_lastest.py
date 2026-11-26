'''`codon/exp/block/hyper_lastest.py`：3 KDA + 1 GQA 子层 + HC(exp=4) 的 hybrid block。'''
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from codon.block.hyper_connections import HyperConnectionBlock
from codon.exp.block.hyper_lastest import (
    BasicBlock,
    BlockOutput,
    Body,
    Coda,
    DenseFFN,
    HyperStack,
    MoEFFN,
    Prelude,
)
from codon.ops import ValueResidualState


def _small(**kwargs):
    '''小尺寸配置，跑得快。'''
    config = dict(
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
        dropout=0.0,
    )
    config.update(kwargs)
    return config


def _run(block, streams, batch=2, seq=5, state=None, caches=None, output_attentions=False):
    return block(
        hidden_states=streams,
        attention_mask=None,
        output_attentions=output_attentions,
        position_emb=None,
        embedding_start=0,
        embedding_pos=None,
        past_key_values=caches,
        value_residual_state=state,
    )


class TestFfnWrappers(unittest.TestCase):
    def test_dense_ffn_shape_and_no_aux(self):
        ffn = DenseFFN(32, dropout=0.0)
        out = ffn(torch.randn(2, 5, 32))
        self.assertEqual(tuple(out.shape), (2, 5, 32))
        self.assertIsNone(ffn.last_aux_loss)

    def test_moe_ffn_shape_and_aux_in_train(self):
        ffn = MoEFFN(32, top_k=1, num_experts=4, num_shared_experts=0, use_aux_loss=True)
        ffn.train()
        out = ffn(torch.randn(2, 5, 32))
        self.assertEqual(tuple(out.shape), (2, 5, 32))
        self.assertIsNotNone(ffn.last_aux_loss)

    def test_moe_ffn_aux_is_none_in_eval(self):
        ffn = MoEFFN(32, top_k=1, num_experts=4, num_shared_experts=0, use_aux_loss=True)
        ffn.eval()
        ffn(torch.randn(2, 5, 32))
        self.assertIsNone(ffn.last_aux_loss)


class TestBasicBlock(unittest.TestCase):
    def test_sublayer_count_and_shapes(self):
        block = BasicBlock(**_small(num_kda=3))
        self.assertEqual(block.num_sublayers, 4)
        self.assertEqual(len(block.layers), 4)
        streams = torch.randn(2, 2, 5, 32)
        out = _run(block, streams)
        self.assertIsInstance(out, BlockOutput)
        self.assertEqual(tuple(out.output.shape), (2, 2, 5, 32))
        self.assertEqual(len(out.past_key_values), 4)

    def test_attention_kinds(self):
        from codon.block.attention import KimiDeltaAttention, MultiHeadAttention
        block = BasicBlock(**_small(num_kda=3))
        kinds = [type(layer.inner.attn) for layer in block.layers]
        self.assertEqual(kinds[:3], [KimiDeltaAttention] * 3)
        self.assertIs(kinds[3], MultiHeadAttention)

    def test_value_residual_only_on_gqa(self):
        block = BasicBlock(**_small(num_kda=3), value_residual='learnable')
        for layer in block.layers[:-1]:
            self.assertIsNone(layer.inner.attn.v_res)
        self.assertIsNotNone(block.layers[-1].inner.attn.v_res)
        self.assertEqual(block.layers[-1].inner.attn.v_res.mode, 'learnable')

    def test_value_residual_can_be_disabled(self):
        block = BasicBlock(**_small(), value_residual='none')
        self.assertIsNone(block.layers[-1].inner.attn.v_res)

    def test_aux_loss_accumulates_over_moe_sublayers(self):
        block = BasicBlock(**_small(num_kda=3), gqa_ffn='dense')
        block.train()
        out = _run(block, torch.randn(2, 2, 5, 32))
        # 3 个 KDA 子层是 MoE、GQA 子层是 dense -> aux_loss 至少来自 3 个子层，非 NaN
        self.assertIsNotNone(out.aux_loss)
        self.assertTrue(torch.isfinite(out.aux_loss))

    def test_dense_gqa_has_no_aux(self):
        block = BasicBlock(**_small(), gqa_ffn='dense')
        self.assertIsInstance(block.layers[-1].inner.ffn, DenseFFN)
        self.assertIsInstance(block.layers[0].inner.ffn, MoEFFN)

    def test_wraps_each_sublayer_with_hc(self):
        block = BasicBlock(**_small(num_kda=3))
        for layer in block.layers:
            self.assertIsInstance(layer, HyperConnectionBlock)
            self.assertEqual(layer.num_streams, 2)

    def test_rejects_wrong_stream_count(self):
        block = BasicBlock(**_small())
        with self.assertRaises(ValueError):
            _run(block, torch.randn(3, 2, 5, 32))

    def test_rejects_wrong_cache_count(self):
        block = BasicBlock(**_small())
        with self.assertRaises(ValueError):
            _run(block, torch.randn(2, 2, 5, 32), caches=[None])

    def test_layer_index_continuous_inside_block(self):
        block = BasicBlock(**_small(num_kda=3), layer_offset=10)
        indices = []
        for layer in block.layers:
            indices.extend([layer.hc_attn.layer_index, layer.hc_ffn.layer_index])
        self.assertEqual(indices, [20, 21, 22, 23, 24, 25, 26, 27])

    def test_output_attentions_collects_per_sublayer(self):
        # KDA 不返回 attention weights（只有实现了 MHA 式 score 的层会返回），
        # 所以 2 个子层里只有 GQA 那一个贡献权重
        block = BasicBlock(**_small(num_kda=1))
        out = _run(block, torch.randn(2, 2, 5, 32), output_attentions=True)
        self.assertEqual(len(out.attention_weights), 1)


class TestVariants(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(Prelude(**_small()).role, 'prelude')
        self.assertEqual(Body(**_small()).role, 'body')
        self.assertEqual(Coda(**_small()).role, 'coda')

    def test_prelude_and_body_use_moe_for_gqa(self):
        for cls in (Prelude, Body):
            block = cls(**_small(), gqa_ffn='dense')   # 被强制回 'moe'
            self.assertEqual(block.gqa_ffn, 'moe')
            self.assertIsInstance(block.layers[-1].inner.ffn, MoEFFN)

    def test_coda_uses_dense_for_gqa(self):
        block = Coda(**_small(), gqa_ffn='moe')       # 被强制成 'dense'
        self.assertEqual(block.gqa_ffn, 'dense')
        self.assertIsInstance(block.layers[-1].inner.ffn, DenseFFN)
        # KDA 子层仍然是 MoE
        self.assertIsInstance(block.layers[0].inner.ffn, MoEFFN)


class TestHyperStack(unittest.TestCase):
    def test_block_composition(self):
        stack = HyperStack(num_blocks=3, **_small(num_kda=1))
        self.assertEqual([b.role for b in stack.blocks], ['prelude', 'body', 'coda'])
        # layer_index 跨 block 连续：3 个 block × 2 个子层 × 2 个连接
        indices = [
            hc.layer_index
            for block in stack.blocks
            for layer in block.layers
            for hc in (layer.hc_attn, layer.hc_ffn)
        ]
        self.assertEqual(indices, list(range(12)))

    def test_rejects_single_block(self):
        with self.assertRaises(ValueError):
            HyperStack(num_blocks=1, **_small())

    def test_forward_reduces_streams(self):
        stack = HyperStack(num_blocks=2, **_small(num_kda=1))
        out = stack(hidden_states=torch.randn(2, 5, 32))
        self.assertEqual(tuple(out.output.shape), (2, 5, 32))

    def test_alloc_cache_and_seq_length(self):
        stack = HyperStack(num_blocks=2, **_small(num_kda=1))
        caches = stack.alloc_cache()
        self.assertEqual(len(caches), 2)
        self.assertEqual([len(c) for c in caches], [2, 2])
        out = stack(hidden_states=torch.randn(2, 7, 32), past_key_values=caches)
        self.assertEqual(tuple(out.output.shape), (2, 7, 32))
        for block_caches in caches:
            for cache in block_caches:
                self.assertEqual(cache.seq_length, 7)
        self.assertEqual([len(c) for c in out.past_key_values], [2, 2])

    def test_prefill_matches_token_by_token(self):
        torch.manual_seed(0)
        stack = HyperStack(num_blocks=2, **_small(num_kda=1), value_residual='learnable')
        stack.eval()
        seq = 5
        x = torch.randn(2, seq, 32)

        with torch.no_grad():
            prefill = stack(hidden_states=x, past_key_values=stack.alloc_cache())

            # 逐 token decode：cache 跨步复用，state 必须每步新建
            # （V_1 是逐位置的，prefill 时带整段 L 维，decode 时只有当前这一步）
            step_caches = stack.alloc_cache()
            outputs = []
            for t in range(seq):
                out = stack(hidden_states=x[:, t:t + 1], past_key_values=step_caches)
                outputs.append(out.output)
            decode = torch.cat(outputs, dim=1)

        self.assertEqual(tuple(prefill.output.shape), tuple(decode.shape))
        max_diff = (prefill.output - decode).abs().max().item()
        self.assertLess(max_diff, 1e-5, f'prefill vs decode max diff = {max_diff:.3e}')

    def test_default_value_residual_state_is_created(self):
        stack = HyperStack(num_blocks=2, **_small(num_kda=1), value_residual='learnable')
        # 不传 state 也能跑（内部新建），且 Coda 的 GQA 确实参与了混合
        out = stack(hidden_states=torch.randn(2, 5, 32))
        self.assertEqual(tuple(out.output.shape), (2, 5, 32))
        coda_gqa = stack.blocks[-1].layers[-1].inner.attn
        self.assertIsNotNone(coda_gqa.v_res)

    def test_gradients_flow_to_hc_and_vr(self):
        # 不能传 cache：本仓的 KVLayerCache 是推理用的，写入时会切断 k/v 的梯度图
        stack = HyperStack(num_blocks=2, **_small(num_kda=1), value_residual='learnable',
                           use_cache=False)
        stack.train()
        out = stack(hidden_states=torch.randn(2, 5, 32))
        loss = out.output.square().mean()
        if out.aux_loss is not None:
            loss = loss + out.aux_loss
        loss.backward()

        hc = stack.blocks[-1].layers[0].hc_attn
        self.assertIsNotNone(hc.static_alpha.grad)
        self.assertIsNotNone(hc.dynamic_alpha_fn.grad)
        self.assertTrue(torch.isfinite(hc.static_alpha.grad).all())
        self.assertTrue(torch.isfinite(hc.dynamic_beta_fn.grad).all())

        # Coda 的 GQA 是 value 族里第二个执行到的层 -> 真正做混合，λ 有梯度
        coda_vr = stack.blocks[-1].layers[-1].inner.attn.v_res
        self.assertIsNotNone(coda_vr.lambda_current.grad)
        self.assertTrue(torch.isfinite(coda_vr.lambda_current.grad).all())
        # Prelude 是族首层，只登记 V_1，λ 不该有梯度
        prelude_vr = stack.blocks[0].layers[-1].inner.attn.v_res
        self.assertIsNone(prelude_vr.lambda_first.grad)


class TestCompileTrain(unittest.TestCase):
    '''`compile_train=True`：每个子层单独 torch.compile（只在训练态生效）。'''

    def test_wraps_each_sublayer_without_changing_state_dict(self):
        eager = BasicBlock(**_small(num_kda=1))
        compiled = BasicBlock(**_small(num_kda=1), compile_train=True)

        self.assertFalse(eager.compile_train)
        self.assertTrue(compiled.compile_train)
        self.assertEqual(len(compiled._compiled_calls), compiled.num_sublayers)
        self.assertEqual(len(eager._compiled_calls), 0)
        # 参数名不变（编译是替换 forward 的闭包，不改模块结构）
        self.assertEqual(list(eager.state_dict().keys()), list(compiled.state_dict().keys()))
        # 重复调用不再包
        self.assertEqual(compiled.enable_compile_train('default'), 0)

    def test_eval_forward_untouched(self):
        block = BasicBlock(**_small(num_kda=1), compile_train=True)
        block.eval()
        streams = torch.randn(2, 2, 5, 32)
        out = _run(block, streams)
        self.assertEqual(tuple(out.output.shape), (2, 2, 5, 32))
        # eval 走 eager，不建图
        self.assertTrue(all(
            getattr(layer, '_compile_train_failed', False) is False for layer in block.layers))

    @unittest.skipUnless(torch.cuda.is_available(), 'compile 测试需要 CUDA')
    def test_training_step_matches_eager(self):
        torch.manual_seed(0)
        ref = BasicBlock(**_small(num_kda=1))
        eager = copy.deepcopy(ref).cuda().bfloat16().train()
        compiled = BasicBlock(**_small(num_kda=1), compile_train=True).cuda().bfloat16().train()
        compiled.load_state_dict(ref.state_dict())

        torch.manual_seed(1)
        streams = torch.randn(2, 2, 16, 32, device='cuda', dtype=torch.bfloat16)

        def step(block):
            block.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = _run(block, streams)
            loss = out.output.float().pow(2).mean()
            if out.aux_loss is not None:
                loss = loss + out.aux_loss.float()
            loss.backward()
            return loss.item()

        loss_eager = step(eager)
        loss_compiled = step(compiled)
        rel = abs(loss_compiled - loss_eager) / max(abs(loss_eager), 1e-6)
        self.assertLess(rel, 5e-2, f'loss rel diff = {rel:.3e}')
        for name, param in compiled.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)

    @unittest.skipUnless(torch.cuda.is_available(), 'compile 测试需要 CUDA')
    def test_sublayer_compile_skips_kda_layer_compile(self):
        # 子层已经整体编译时，KDA 内部不应再嵌一层整层编译
        block = BasicBlock(**_small(num_kda=1), compile_train=True,
                           kda_compile_train=True).cuda().bfloat16().train()
        streams = torch.randn(2, 2, 8, 32, device='cuda', dtype=torch.bfloat16)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _run(block, streams)
        for layer in block.layers:
            attn = layer.inner.attn
            if hasattr(attn, '_compiled_key'):
                self.assertIsNone(attn._compiled_key)


if __name__ == '__main__':
    unittest.main()
