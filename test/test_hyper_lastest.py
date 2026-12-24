'''`codon/exp/block/hyper_lastest.py`: a hybrid block with 3 KDA + 1 GQA sublayer and HC(exp=4).'''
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
from codon.model.cache import ModelCache


def _small(**kwargs):
    '''A small config that runs fast.'''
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
        # The 3 KDA sublayers are MoE and the GQA sublayer is dense -> aux_loss comes from at least 3 sublayers and is not NaN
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
        # KDA returns no attention weights (only layers implementing MHA-style scores do),
        # so of the 2 sublayers only the GQA one contributes weights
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
            block = cls(**_small(), gqa_ffn='dense')   # forced back to 'moe'
            self.assertEqual(block.gqa_ffn, 'moe')
            self.assertIsInstance(block.layers[-1].inner.ffn, MoEFFN)

    def test_coda_uses_dense_for_gqa(self):
        block = Coda(**_small(), gqa_ffn='moe')       # forced to 'dense'
        self.assertEqual(block.gqa_ffn, 'dense')
        self.assertIsInstance(block.layers[-1].inner.ffn, DenseFFN)
        # The KDA sublayers are still MoE
        self.assertIsInstance(block.layers[0].inner.ffn, MoEFFN)


class TestHyperStack(unittest.TestCase):
    def test_block_composition(self):
        stack = HyperStack(num_blocks=3, **_small(num_kda=1))
        self.assertEqual([b.role for b in stack.blocks], ['prelude', 'body', 'coda'])
        # layer_index is continuous across blocks: 3 blocks x 2 sublayers x 2 connections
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
        self.assertIsInstance(caches, ModelCache)
        self.assertEqual(len(caches), 4)
        self.assertEqual(
            set(caches.keys()),
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )
        out = stack(hidden_states=torch.randn(2, 7, 32), past_key_values=caches)
        self.assertEqual(tuple(out.output.shape), (2, 7, 32))
        self.assertIs(out.past_key_values, caches)
        for cache in caches.values():
            self.assertEqual(cache.seq_length, 7)

    def test_empty_model_cache_is_filled_in_place_and_legacy_list_is_converted(self):
        stack = HyperStack(num_blocks=2, **_small(num_kda=1))
        x = torch.randn(2, 4, 32)
        caches = ModelCache()
        out = stack(hidden_states=x, past_key_values=caches)
        self.assertIs(out.past_key_values, caches)
        self.assertEqual(len(caches), 4)
        self.assertEqual(caches.seq_length, 4)

        fresh = stack.alloc_cache()
        legacy = [[fresh[(i, j)] for j in range(2)] for i in range(2)]
        out = stack(hidden_states=x, past_key_values=legacy)
        self.assertIsInstance(out.past_key_values, ModelCache)
        self.assertEqual(len(out.past_key_values), 4)
        self.assertEqual(out.past_key_values.seq_length, 4)

    def test_prefill_matches_token_by_token(self):
        torch.manual_seed(0)
        stack = HyperStack(num_blocks=2, **_small(num_kda=1), value_residual='learnable')
        stack.eval()
        seq = 5
        x = torch.randn(2, seq, 32)

        with torch.no_grad():
            prefill = stack(hidden_states=x, past_key_values=stack.alloc_cache())

            # Token-by-token decode: the cache is reused across steps, but the state must be rebuilt each step
            # (V_1 is per position: prefill carries the whole L dimension, decode only the current step)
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
        # It also runs without an explicit state (built internally), and Coda's GQA really joins the mix
        out = stack(hidden_states=torch.randn(2, 5, 32))
        self.assertEqual(tuple(out.output.shape), (2, 5, 32))
        coda_gqa = stack.blocks[-1].layers[-1].inner.attn
        self.assertIsNotNone(coda_gqa.v_res)

    def test_gradients_flow_to_hc_and_vr(self):
        # No cache here: this repo's KVLayerCache is for inference and cuts the k/v gradient graph on write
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

        # Coda's GQA is the second layer executed in the value family -> it mixes and lambda gets a gradient
        coda_vr = stack.blocks[-1].layers[-1].inner.attn.v_res
        self.assertIsNotNone(coda_vr.lambda_current.grad)
        self.assertTrue(torch.isfinite(coda_vr.lambda_current.grad).all())
        # Prelude is the family head and only registers V_1, so lambda may not get a gradient
        prelude_vr = stack.blocks[0].layers[-1].inner.attn.v_res
        self.assertIsNone(prelude_vr.lambda_first.grad)


class TestCompileTrain(unittest.TestCase):
    '''`compile_train=True`: each sublayer is torch.compile'd individually (only active in train mode).'''

    def test_wraps_each_sublayer_without_changing_state_dict(self):
        eager = BasicBlock(**_small(num_kda=1))
        compiled = BasicBlock(**_small(num_kda=1), compile_train=True)

        self.assertFalse(eager.compile_train)
        self.assertTrue(compiled.compile_train)
        self.assertEqual(len(compiled._compiled_calls), compiled.num_sublayers)
        self.assertEqual(len(eager._compiled_calls), 0)
        # Parameter names are unchanged (compiling swaps a forward closure, not the module structure)
        self.assertEqual(list(eager.state_dict().keys()), list(compiled.state_dict().keys()))
        # Calling again does not wrap twice
        self.assertEqual(compiled.enable_compile_train('default'), 0)

    def test_eval_forward_untouched(self):
        block = BasicBlock(**_small(num_kda=1), compile_train=True)
        block.eval()
        streams = torch.randn(2, 2, 5, 32)
        out = _run(block, streams)
        self.assertEqual(tuple(out.output.shape), (2, 2, 5, 32))
        # eval stays eager and builds no graph
        self.assertTrue(all(
            getattr(layer, '_compile_train_failed', False) is False for layer in block.layers))

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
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

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
    def test_sublayer_compile_skips_kda_layer_compile(self):
        # When the sublayer is already fully compiled, KDA must not nest another whole-layer compile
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
