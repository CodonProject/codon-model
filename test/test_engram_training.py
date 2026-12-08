'''Tests for Engram training integration: sparse optimizer, document
boundaries, chunked/dedup paths, index sharing, table checkpoints, and the
pretrain pipeline (Engram parameter group, Muon option, resume).'''
import io
import os
import sys
import types
import unittest
from unittest import mock

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch

from codon.block.engram import Engram, EngramConfig, share_engram_indices
from codon.motif.motif_a1 import MotifA1
from codon.ops.engram import build_ngram_indices
from codon.utils.tokens import TokenCompression, apply_token_compression_to_batch
from codon.optim import Muon, RowSparseAdam
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline


B, L, D = 2, 8, 32


def tiny_config(**overrides) -> EngramConfig:
    values = dict(
        vocab_size=64, hidden_size=D, ngram_orders=(2, 3),
        num_heads=4, head_dim=8, table_size=53,
        conv_kernel=4, conv_dilation=3,
        zero_init_output=False,
    )
    values.update(overrides)
    return EngramConfig(**values)


def make_ids(seed=0, shape=(B, L), vocab=64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, shape, generator=generator)


class TestRowSparseAdam(unittest.TestCase):

    def test_dense_matches_adamw(self):
        torch.manual_seed(0)
        init = torch.randn(2, 5, 4)
        grad = torch.randn(2, 5, 4)
        sparse_opt = RowSparseAdam([init.clone()], lr=1e-2, betas=(0.9, 0.95))
        adamw = torch.optim.AdamW([init.clone()], lr=1e-2, betas=(0.9, 0.95),
                                  weight_decay=0.0)
        for _ in range(3):
            sparse_opt.param_groups[0]['params'][0].grad = grad.clone()
            adamw.param_groups[0]['params'][0].grad = grad.clone()
            sparse_opt.step()
            adamw.step()
        torch.testing.assert_close(
            sparse_opt.param_groups[0]['params'][0],
            adamw.param_groups[0]['params'][0],
            atol=1e-6, rtol=1e-5,
        )

    def test_sparse_grad_matches_dense_on_touched_rows(self):
        torch.manual_seed(0)
        init = torch.randn(2, 5, 4)
        dense_grad = torch.randn(2, 5, 4)
        masked = torch.zeros_like(dense_grad)
        masked[1, 2] = dense_grad[1, 2]
        masked[0, 3, 1] = dense_grad[0, 3, 1]

        dense_param = init.clone()
        sparse_param = init.clone()
        adamw = torch.optim.AdamW([dense_param], lr=1e-2, betas=(0.9, 0.95),
                                  weight_decay=0.0)
        row_opt = RowSparseAdam([sparse_param], lr=1e-2, betas=(0.9, 0.95))
        for _ in range(3):
            dense_param.grad = masked.clone()
            sparse_param.grad = masked.to_sparse()
            adamw.step()
            row_opt.step()

        torch.testing.assert_close(dense_param[1, 2], sparse_param[1, 2], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(dense_param[0, 3], sparse_param[0, 3], atol=1e-6, rtol=1e-5)
        # Untouched rows never move.
        self.assertTrue(torch.equal(dense_param[0, 0], sparse_param[0, 0]))

    def test_state_dict_roundtrip(self):
        torch.manual_seed(0)
        init = torch.randn(2, 5, 4)
        grad = torch.randn(2, 5, 4)
        opt = RowSparseAdam([init.clone()], lr=1e-2, betas=(0.9, 0.95))
        for _ in range(2):
            opt.param_groups[0]['params'][0].grad = grad.clone()
            opt.step()

        new_param = opt.param_groups[0]['params'][0].detach().clone()
        resumed = RowSparseAdam([new_param], lr=1e-2, betas=(0.9, 0.95))
        buffer = io.BytesIO()
        torch.save(opt.state_dict(), buffer)
        buffer.seek(0)
        resumed.load_state_dict(torch.load(buffer))

        opt.param_groups[0]['params'][0].grad = grad.clone()
        new_param.grad = grad.clone()
        opt.step()
        resumed.step()
        torch.testing.assert_close(
            new_param, opt.param_groups[0]['params'][0], atol=1e-6, rtol=1e-5,
        )

    def test_state_dtype_matches_fp32_and_halves_moments(self):
        torch.manual_seed(0)
        init = torch.randn(3, 7, 6)
        grad = torch.randn(3, 7, 6)
        mask = torch.zeros_like(grad)
        mask[1, 2] = grad[1, 2]
        mask[0, 5, 3] = grad[0, 5, 3]
        masked = mask.to_sparse()
        fp32_param, fp16_param = init.clone(), init.clone()
        fp32_opt = RowSparseAdam([fp32_param], lr=1e-2, betas=(0.9, 0.95))
        fp16_opt = RowSparseAdam(
            [fp16_param], lr=1e-2, betas=(0.9, 0.95),
            state_dtype=torch.float16,
        )
        for _ in range(3):
            fp32_param.grad = masked.clone()
            fp16_param.grad = masked.clone()
            fp32_opt.step()
            fp16_opt.step()
        torch.testing.assert_close(fp16_param, fp32_param, atol=2e-3, rtol=2e-3)
        state = fp16_opt.state[fp16_param]
        touched = state['row_ids'].numel()
        self.assertEqual(state['exp_avg'].dtype, torch.float16)
        self.assertEqual(state['exp_avg_sq'].dtype, torch.float16)
        self.assertEqual(touched, 2)
        # Only the touched rows got state; untouched rows are bit-exact.
        untouched = torch.ones(fp32_param.shape, dtype=torch.bool)
        untouched[1, 2] = False
        untouched[0, 5] = False
        self.assertTrue(torch.equal(fp16_param[untouched], init[untouched]))

    def test_legacy_rows_dict_state_migrates(self):
        param = torch.randn(2, 5, 4)
        m0 = torch.randn(4)
        v0 = torch.rand(4) + 0.1
        m3 = torch.randn(4)
        v3 = torch.rand(4) + 0.1
        opt = RowSparseAdam([param], lr=1e-2, betas=(0.9, 0.95))
        legacy = {
            'state': {
                0: {'step': 2, 'rows': {0: (m0, v0), 3: (m3, v3)}},
            },
            'param_groups': [{
                'lr': 1e-2, 'betas': (0.9, 0.95), 'eps': 1e-8,
                'weight_decay': 0.0, 'state_dtype': None, 'params': [0],
            }],
        }
        opt.load_state_dict(legacy)
        state = opt.state[param]
        self.assertNotIn('rows', state)
        self.assertTrue(torch.equal(state['row_ids'], torch.tensor([0, 3])))
        self.assertTrue(torch.equal(state['exp_avg'][0], m0))
        self.assertTrue(torch.equal(state['exp_avg'][1], m3))
        self.assertTrue(torch.equal(state['exp_avg_sq'][1], v3))


class TestEngramTrainingFeatures(unittest.TestCase):

    def test_document_boundaries_reset_ngrams(self):
        first = torch.tensor([[11, 12, 13, 14, 15, 16]])
        second = torch.tensor([[11, 21, 22, 23]])
        concatenated = torch.cat([first, second], dim=-1)
        doc_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1]])
        cfg = tiny_config()
        joined = build_ngram_indices(concatenated, orders=cfg.ngram_orders,
                                     num_heads=cfg.num_heads,
                                     table_sizes=cfg.table_size,
                                     pad_id=cfg.pad_id, document_ids=doc_ids)
        separate = build_ngram_indices(second, orders=cfg.ngram_orders,
                                       num_heads=cfg.num_heads,
                                       table_sizes=cfg.table_size,
                                       pad_id=cfg.pad_id)
        self.assertTrue(torch.equal(joined[:, first.shape[1]:], separate))

    def test_chunked_memory_matches_full(self):
        torch.manual_seed(0)
        full_cfg = tiny_config()
        chunk_cfg = tiny_config(memory_chunk_size=2)
        full = Engram(full_cfg)
        chunked = Engram(chunk_cfg)
        chunked.load_state_dict(full.state_dict())
        ids = make_ids()
        hidden = torch.randn(B, L, D)
        expected = full(hidden, input_ids=ids).hidden_states
        actual = chunked(hidden, input_ids=ids).hidden_states
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_dedup_matches_direct_lookup(self):
        torch.manual_seed(0)
        direct = Engram(tiny_config())
        dedup = Engram(tiny_config(dedup_lookup=True))
        dedup.load_state_dict(direct.state_dict())
        ids = make_ids(seed=1, shape=(1, 3))
        # Force repeated keys so dedup actually merges rows.
        ids = torch.where(ids > 32, ids - 16, ids)
        hidden = torch.randn(1, 3, D)
        torch.testing.assert_close(
            dedup(hidden, input_ids=ids).hidden_states,
            direct(hidden, input_ids=ids).hidden_states,
            atol=1e-5, rtol=1e-5,
        )

    def test_share_engram_indices(self):
        torch.manual_seed(0)
        first = Engram(tiny_config())
        second = Engram(tiny_config())
        ids = make_ids()
        shared = share_engram_indices([first, second], ids)
        self.assertTrue(torch.equal(shared, first.prefetch_indices(ids)))
        self.assertTrue(torch.equal(first.prefetch_indices(ids),
                                    second.prefetch_indices(ids)))
        other = Engram(tiny_config(hash_seed=1))
        with self.assertRaises(ValueError):
            share_engram_indices([first, other], ids)

    def test_table_checkpoint_export_import(self):
        torch.manual_seed(0)
        source = Engram(tiny_config())
        target = Engram(tiny_config())
        target.load_state_dict(source.state_dict())
        full = source.export_tables()
        target.import_tables(full)
        ids = make_ids()
        hidden = torch.randn(B, L, D)
        torch.testing.assert_close(
            target(hidden, input_ids=ids).hidden_states,
            source(hidden, input_ids=ids).hidden_states,
            atol=1e-6, rtol=1e-6,
        )

        meta = source.checkpoint_meta()
        self.assertIsNotNone(meta)
        restored = Engram(tiny_config())
        restored.load_state_dict(source.state_dict())
        restored.load_checkpoint_meta(meta)
        torch.testing.assert_close(
            restored(hidden, input_ids=ids).hidden_states,
            source(hidden, input_ids=ids).hidden_states,
            atol=1e-6, rtol=1e-6,
        )

    def test_sparse_gradient_matches_dense(self):
        torch.manual_seed(0)
        dense = Engram(tiny_config(sparse_grad=False))
        sparse = Engram(tiny_config(sparse_grad=True))
        sparse.load_state_dict(dense.state_dict())
        ids = make_ids()
        hidden = torch.randn(B, L, D)
        dense(hidden, input_ids=ids).hidden_states.sum().backward()
        sparse(hidden, input_ids=ids).hidden_states.sum().backward()
        self.assertTrue(sparse.tables.grad.is_sparse)
        torch.testing.assert_close(
            sparse.tables.grad.to_dense(), dense.tables.grad,
            atol=1e-6, rtol=1e-6,
        )

    def test_offload_gather_dedups_repeated_rows(self):
        torch.manual_seed(0)
        ref = Engram(tiny_config())
        offload = Engram(tiny_config(), offload_tables=True)
        offload.load_state_dict(ref.state_dict())
        ids = make_ids(seed=7, shape=(1, 4))
        ids[:, 2] = ids[:, 0]  # repeated bigram -> repeated table rows
        indices = offload.prefetch_indices(ids)
        torch.testing.assert_close(
            offload.lookup(indices), ref.lookup(indices),
            atol=1e-6, rtol=1e-6,
        )

    def test_int32_indices_match_int64(self):
        ids = make_ids()
        cfg = tiny_config()
        kwargs = dict(
            orders=cfg.ngram_orders, num_heads=cfg.num_heads,
            table_sizes=cfg.table_size, pad_id=cfg.pad_id,
        )
        ref = build_ngram_indices(ids, **kwargs)
        out = build_ngram_indices(ids, index_dtype=torch.int32, **kwargs)
        self.assertEqual(out.dtype, torch.int32)
        self.assertTrue(torch.equal(out.long(), ref))

    def test_engram_int32_lookup_matches_int64(self):
        torch.manual_seed(0)
        ref = Engram(tiny_config())
        compact = Engram(tiny_config(index_dtype='int32'))
        compact.load_state_dict(ref.state_dict())
        ids = make_ids()
        indices = compact.prefetch_indices(ids)
        self.assertEqual(indices.dtype, torch.int32)
        self.assertTrue(torch.equal(indices.long(), ref.prefetch_indices(ids)))
        hidden = torch.randn(B, L, D)
        torch.testing.assert_close(
            compact(hidden, input_ids=ids).hidden_states,
            ref(hidden, input_ids=ids).hidden_states,
            atol=1e-6, rtol=1e-6,
        )

    def test_token_compression_batch_helper(self):
        compression = TokenCompression(
            mapping=torch.tensor([0, 1, 2, 2, 3]),
            compressed_vocab_size=4,
        )
        batch = {
            'input_ids': torch.tensor([[1, 2, 3, 4]]),
            'labels': torch.tensor([[4, 3, 2, 1]]),
        }
        mapped = apply_token_compression_to_batch(batch, compression)
        self.assertTrue(torch.equal(mapped['input_ids'], torch.tensor([[1, 2, 2, 3]])))
        self.assertTrue(torch.equal(mapped['labels'], batch['labels']))
        self.assertTrue(torch.equal(batch['input_ids'], torch.tensor([[1, 2, 3, 4]])))
        tensor = apply_token_compression_to_batch(batch['input_ids'], compression)
        self.assertTrue(torch.equal(tensor, mapped['input_ids']))


class _FakeTokenizer:
    class _Fast:
        eos_token_id = 0

    fast_tokenizer = _Fast()


def build_tiny_motif(engram_layers=None):
    return MotifA1(
        vocab_size=64, model_dim=D, num_layers=2, num_heads=4,
        num_kv_heads=2, dropout=0.0, engram_layers=engram_layers,
        engram_kwargs=dict(num_heads=4, head_dim=8, table_size=53,
                           zero_init_output=False),
    )


class TestPretrainIntegration(unittest.TestCase):

    def _pipeline(self, model, **overrides):
        config = PretrainConfig(
            compiled=False, save_every_steps=0, use_progress=False,
            sanity_every_steps=0, **overrides,
        )
        pipeline = PretrainPipeline(model, _FakeTokenizer(), config)
        pipeline._total_steps = 4
        pipeline._build_optimizer_and_scheduler()
        return pipeline

    def test_engram_parameter_group_and_clip(self):
        model = build_tiny_motif(engram_layers=[1])
        pipeline = self._pipeline(model)
        self.assertEqual(set(pipeline.optimizers()), {'backbone', 'engram_tables'})
        table = model.engrams['1'].tables
        table_lr = pipeline.optimizers()['engram_tables'].param_groups[0]['lr']
        self.assertAlmostEqual(table_lr, 5.0 * 3e-4, places=7)
        backbone_ids = {
            id(param) for group in pipeline.optimizers()['backbone'].param_groups
            for param in group['params']
        }
        self.assertNotIn(id(table), backbone_ids)
        self.assertIn(id(table), pipeline._engram_table_ids)

        ids = make_ids(seed=2, shape=(2, 6))
        labels = make_ids(seed=3, shape=(2, 6))
        batch = (types.SimpleNamespace(seq_len=6), ids, labels)
        before = table.detach().clone()
        pipeline.train_step(batch)
        self.assertFalse(torch.equal(before, table))
        self.assertIsNotNone(table.grad)
        self.assertTrue(table.grad.is_sparse)

    def test_motif_engram_forward_and_state_payload_resume(self):
        model = build_tiny_motif(engram_layers=[1])
        pipeline = self._pipeline(model)
        ids = make_ids(seed=4, shape=(2, 6))
        labels = make_ids(seed=5, shape=(2, 6))
        batch = (types.SimpleNamespace(seq_len=6), ids, labels)
        pipeline.train_step(batch)

        payload = pipeline.state_payload()
        self.assertIn('engram', payload)
        self.assertIn('engram_tables', payload['optimizers'])
        self.assertIsNotNone(payload['engram'][0]['meta'])
        saved_tables = model.engrams['1'].tables.detach().clone()

        resumed = self._pipeline(model)
        resumed._apply_payload(payload)
        self.assertTrue(torch.equal(model.engrams['1'].tables, saved_tables))
        self.assertEqual(
            resumed.optimizers()['engram_tables'].state_dict()['state'][0]['step'],
            pipeline.optimizers()['engram_tables'].state_dict()['state'][0]['step'],
        )

    def test_muon_optimizer_option(self):
        model = build_tiny_motif()
        pipeline = self._pipeline(model, use_muon=True, muon_lr_multiplier=2.0)
        optimizers = pipeline.optimizers()
        self.assertIn('muon', optimizers)
        self.assertIn('backbone', optimizers)
        self.assertIsInstance(optimizers['muon'], Muon)
        self.assertAlmostEqual(
            optimizers['muon'].param_groups[0]['lr'], 2.0 * 3e-4, places=7,
        )
        muon_ids = {
            id(param) for group in optimizers['muon'].param_groups
            for param in group['params']
        }
        # Embeddings stay on AdamW.
        self.assertNotIn(id(model.token_emb.weight), muon_ids)

    def test_motif_shares_indices_across_layers(self):
        model = build_tiny_motif(engram_layers=[0, 1])
        ids = make_ids(seed=6, shape=(2, 6))
        calls = []
        original = Engram.prefetch_indices

        def counting(module, *args, **kwargs):
            calls.append(module)
            return original(module, *args, **kwargs)

        with mock.patch.object(Engram, 'prefetch_indices', counting):
            model(ids)
        self.assertEqual(len(calls), 1)

    def test_offload_dedup_heuristic_preserves_values(self):
        model = Engram(tiny_config(), offload_tables=True)
        ids = make_ids(seed=13, shape=(3, 6))
        indices = model.prefetch_indices(ids)
        ref = model.lookup(indices)
        model.config.offload_dedup = False
        no_dedup = model.lookup(indices)
        model.config.offload_dedup = True
        model.config.offload_dedup_min_reuse = 0.0
        dedup = model.lookup(indices)
        self.assertTrue(torch.equal(ref, no_dedup))
        self.assertTrue(torch.equal(ref, dedup))

    def test_motif_offload_auto_prefetch(self):
        model = build_tiny_motif(engram_layers=[1])
        config = EngramConfig(
            vocab_size=64, hidden_size=D, ngram_orders=(2, 3),
            num_heads=4, head_dim=8, table_size=53, zero_init_output=False,
            auto_prefetch=True,
        )
        model.engrams['1'] = Engram(config, offload_tables=True)
        ids = make_ids(seed=14, shape=(2, 6))
        calls = []
        original = Engram.prefetch_embeddings

        def counting(module, *args, **kwargs):
            calls.append(module)
            return original(module, *args, **kwargs)

        with mock.patch.object(Engram, 'prefetch_embeddings', counting):
            logits = model(ids).logits
        self.assertEqual(len(calls), 1)
        self.assertEqual(tuple(logits.shape), (2, 6, 64))
        self.assertTrue(torch.isfinite(logits).all())

    def test_engram_reduces_loss_over_steps(self):
        model = build_tiny_motif(engram_layers=[1])
        pipeline = self._pipeline(model)
        ids = make_ids(seed=11, shape=(2, 6))
        labels = make_ids(seed=12, shape=(2, 6))
        batch = (types.SimpleNamespace(seq_len=6), ids, labels)
        losses = []
        for _ in range(30):
            losses.append(pipeline.train_step(batch)['loss/train'])
        self.assertLess(losses[-1], losses[0] * 0.95)

    def test_engram_document_ids_derived_from_eos(self):
        model = build_tiny_motif(engram_layers=[1])
        pipeline = self._pipeline(model)
        ids = torch.tensor([[5, 6, 0, 7, 8], [0, 9, 10, 0, 11]])
        kwargs = pipeline._add_document_ids({'input_ids': ids})
        expected = torch.tensor([[0, 0, 0, 1, 1], [0, 1, 1, 1, 2]])
        self.assertTrue(torch.equal(kwargs['document_ids'], expected))

        # Explicitly passed document_ids are not overwritten.
        explicit = torch.zeros_like(ids)
        kept = pipeline._add_document_ids(
            {'input_ids': ids, 'document_ids': explicit})
        self.assertIs(kept['document_ids'], explicit)

        labels = make_ids(seed=1, shape=(2, 5))
        batch = (types.SimpleNamespace(seq_len=5), ids, labels)
        loss = pipeline.train_step(batch)['loss/train']
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_document_ids_skipped_without_engram(self):
        model = build_tiny_motif(engram_layers=None)
        pipeline = self._pipeline(model)
        ids = torch.tensor([[5, 0, 7]])
        kwargs = pipeline._add_document_ids({'input_ids': ids})
        self.assertNotIn('document_ids', kwargs)

    def test_engram_lr_schedule_constant(self):
        model = build_tiny_motif(engram_layers=[1])
        pipeline = self._pipeline(
            model, engram_lr_schedule='constant', warmup_steps=1)
        sched = pipeline._schedulers['engram_tables']
        self.assertIsInstance(sched, torch.optim.lr_scheduler.LambdaLR)
        for _ in range(6):
            sched.step()
        lr = pipeline.optimizers()['engram_tables'].param_groups[0]['lr']
        self.assertAlmostEqual(lr, 5.0 * 3e-4, places=7)

    def test_engram_lr_schedule_invalid(self):
        with self.assertRaises(ValueError):
            self._pipeline(build_tiny_motif(), engram_lr_schedule='bogus')

    def test_sparse_grads_survive_torch_compile(self):
        model = Engram(tiny_config(sparse_grad=True, zero_init_output=False))
        ids = make_ids(seed=21, shape=(2, 8))
        hidden = torch.randn(2, 8, D, requires_grad=True)

        def step(h, batch_ids):
            out = model(h, batch_ids)
            loss = out.hidden_states.pow(2).mean()
            loss.backward()
            return loss

        compiled = torch.compile(step, backend='eager')
        loss = compiled(hidden, ids)
        self.assertTrue(torch.isfinite(loss))
        grad = model.tables.grad
        self.assertIsNotNone(grad)
        self.assertTrue(grad.is_sparse)


if __name__ == '__main__':
    unittest.main()
