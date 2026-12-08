'''
Core-module tests for Engram (arXiv:2601.07372).

Covers: tokenizer compression, N-gram hash determinism and causality, table-lookup cross-checks,
gate shapes, identity initialisation, gradients and sparse rows, multi-branch sharing, prefetch consistency,
variable-length/short sequences, parameter counting, optimizer training (AdamW updates and loss decrease),
host offload and streaming inference.

Run: python -m pytest test/test_engram.py -q
'''
import os
import sys
import unittest

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from codon.block.engram import Engram, EngramConfig
from codon.ops.engram import (
    MASK31,
    build_ngram_indices,
    make_ngram_salts,
)
from codon.utils.tokens import PackedTokenizer, TokenCompression


B, L, D = 2, 8, 24


def tiny_config(**kwargs) -> EngramConfig:
    params = dict(
        vocab_size=47,
        hidden_size=D,
        ngram_orders=(2, 3),
        num_heads=2,
        head_dim=6,
        table_size=53,
    )
    params.update(kwargs)
    return EngramConfig(**params)


def wordlevel_tokenizer() -> PackedTokenizer:
    vocab = {
        '[unk]': 0,
        '[pad]': 1,
        'A': 2,
        'a': 3,
        ' a': 4,
        'hello': 5,
        ' world': 6,
        'x': 7,
    }
    return PackedTokenizer(tokenizer=Tokenizer(WordLevel(vocab=vocab, unk_token='[unk]')))


def reference_mix(x: int, salt: int) -> int:
    x = (x + salt) & MASK31
    x = (x * 0x9E3779B1) & MASK31
    x ^= x >> 13
    x = (x * 0x85EBCA6B) & MASK31
    x ^= x >> 16
    return x


class TestTokenCompression(unittest.TestCase):
    def test_merges_normalized_text_and_keeps_specials(self):
        packed = wordlevel_tokenizer()
        compression = packed.build_token_compression()
        mapping = compression.mapping

        # 'A', 'a' and ' a' normalize to the same text.
        self.assertEqual(mapping[2].item(), mapping[3].item())
        self.assertEqual(mapping[2].item(), mapping[4].item())
        # Special tokens are never merged into text classes.
        self.assertNotEqual(mapping[0].item(), mapping[2].item())
        self.assertNotEqual(mapping[1].item(), mapping[2].item())
        # ' world' -> 'world' (strip) stays its own class.
        self.assertNotEqual(mapping[6].item(), mapping[5].item())

        self.assertEqual(compression.compressed_vocab_size, 6)
        self.assertAlmostEqual(compression.compression_rate, 1 - 6 / 8)
        self.assertIn(2, compression.merges)
        self.assertEqual(sorted(compression.merges[2]), [2, 3, 4])
        self.assertEqual(compression.texts[2], 'a')
        self.assertIn(0, compression.special_ids)
        self.assertIn(1, compression.special_ids)

        # Every raw id maps into the compressed range and the mapping is total.
        self.assertTrue(bool(((mapping >= 0) & (mapping < 6)).all()))

    def test_save_load_roundtrip(self):
        compression = wordlevel_tokenizer().build_token_compression()
        path = os.path.join(project_root, '_engram_compression_test.pt')
        try:
            compression.save(path)
            loaded = TokenCompression.load(path)
        finally:
            if os.path.exists(path):
                os.remove(path)
        self.assertTrue(torch.equal(compression.mapping, loaded.mapping))
        self.assertEqual(loaded.compressed_vocab_size, compression.compressed_vocab_size)
        self.assertEqual(loaded.merges, compression.merges)
        self.assertEqual(loaded.texts, compression.texts)


class TestNgramHash(unittest.TestCase):
    def test_deterministic_and_in_range(self):
        ids = torch.randint(1, 64, (B, L), generator=torch.Generator().manual_seed(0))
        idx1 = build_ngram_indices(ids, orders=(2, 3), num_heads=2, table_sizes=53)
        idx2 = build_ngram_indices(ids, orders=(2, 3), num_heads=2, table_sizes=53)
        self.assertTrue(torch.equal(idx1, idx2))
        self.assertEqual(idx1.shape, (B, L, 4))
        self.assertTrue(bool((idx1 >= 0).all()))
        self.assertTrue(bool((idx1 < 53).all()))

        # Different seeds produce different hashes.
        idx3 = build_ngram_indices(ids, orders=(2, 3), num_heads=2, table_sizes=53, seed=1)
        self.assertFalse(torch.equal(idx1, idx3))

    def test_matches_scalar_reference(self):
        ids = torch.tensor([[5, 17, 29, 3, 41, 2, 11, 7]])
        orders = (2, 3)
        num_heads = 2
        table_size = 53
        idx = build_ngram_indices(
            ids, orders=orders, num_heads=num_heads, table_sizes=table_size, seed=7
        )
        salts, finals = make_ngram_salts(len(orders), num_heads, max(orders), seed=7)

        for order_index, order in enumerate(orders):
            for head in range(num_heads):
                table_index = order_index * num_heads + head
                for t in range(ids.shape[1]):
                    value = 0
                    for p in range(max(orders) - order, max(orders)):
                        token_index = t - (max(orders) - 1 - p)
                        token = ids[0, token_index].item() if token_index >= 0 else 0
                        value ^= reference_mix(token, int(salts[order_index, head, p]))
                    value = reference_mix(value, int(finals[order_index, head]))
                    self.assertEqual(
                        idx[0, t, table_index].item(),
                        value % table_size,
                        msg=f'order={order} head={head} t={t}',
                    )

    def test_causality(self):
        ids = torch.randint(1, 64, (2, L), generator=torch.Generator().manual_seed(3))
        base = build_ngram_indices(ids, orders=(2, 3), num_heads=2, table_sizes=53)
        changed = ids.clone()
        changed[:, 4] = (changed[:, 4] + 1) % 64
        new = build_ngram_indices(changed, orders=(2, 3), num_heads=2, table_sizes=53)
        # Changing position 4 may only affect positions >= 4.
        self.assertTrue(torch.equal(base[:, :4], new[:, :4]))
        self.assertFalse(torch.equal(base[:, 4:], new[:, 4:]))


class TestEngram(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_identity_initialization(self):
        model = Engram(tiny_config(zero_init_output=True))
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        out = model(hidden, input_ids=ids)
        self.assertTrue(torch.equal(out.hidden_states, hidden))
        self.assertEqual(out.gate.shape, (B, L))
        self.assertEqual(out.indices.shape, (B, L, 4))
        self.assertTrue(bool((out.gate > 0).all() and (out.gate < 1).all()))

    def test_lookup_matches_manual_gather(self):
        model = Engram(tiny_config())
        indices = torch.randint(0, 53, (B, L, model.num_tables))
        actual = model.lookup(indices)
        expected = torch.stack(
            [model.tables[t, indices[..., t], :] for t in range(model.num_tables)],
            dim=2,
        ).flatten(2)
        self.assertTrue(torch.equal(actual, expected))

    def test_prefetch_matches_forward(self):
        model = Engram(tiny_config())
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        indices = model.prefetch_indices(ids)
        direct = model(hidden, indices=indices)
        via_ids = model(hidden, input_ids=ids)
        self.assertTrue(torch.equal(indices, via_ids.indices))
        self.assertTrue(torch.equal(direct.hidden_states, via_ids.hidden_states))

    def test_token_compression_is_applied_before_hashing(self):
        compression = wordlevel_tokenizer().build_token_compression()
        config = tiny_config(vocab_size=8, token_compression=compression)
        model = Engram(config)
        ids = torch.tensor([[2, 3, 4, 5, 6, 7, 2, 3]]).repeat(B, 1)
        mapped = compression.mapping[ids]
        self.assertTrue(torch.equal(model.apply_token_map(ids), mapped))

        expected = build_ngram_indices(
            mapped,
            orders=config.ngram_orders,
            num_heads=config.num_heads,
            table_sizes=config.table_size,
            salts=model._salts,
            finals=model._finals,
            pad_id=config.pad_id,
        )
        self.assertTrue(torch.equal(model.prefetch_indices(ids), expected))
        # The same indices can be supplied pre-computed.
        hidden = torch.randn(B, L, D)
        out = model(hidden, indices=model.prefetch_indices(ids))
        self.assertEqual(out.hidden_states.shape, hidden.shape)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            EngramConfig(vocab_size=8, hidden_size=D, ngram_orders=())
        with self.assertRaises(ValueError):
            EngramConfig(vocab_size=8, hidden_size=D, ngram_orders=(2, 2))
        with self.assertRaises(ValueError):
            EngramConfig(vocab_size=8, hidden_size=D, table_size=0)
        compression = wordlevel_tokenizer().build_token_compression()
        with self.assertRaises(ValueError):
            EngramConfig(vocab_size=9, hidden_size=D, token_compression=compression)

    def test_parameter_counts(self):
        config = tiny_config(num_branches=3)
        model = Engram(config)
        expected_dense = (
            (config.num_branches + 1) * config.d_mem * D
            + 3 * D
            + D * config.conv_kernel
            + config.num_branches
        )
        self.assertEqual(model.sparse_parameter_count, config.num_tables * 53 * 6)
        self.assertEqual(model.dense_parameter_count, expected_dense)
        self.assertEqual(model.active_parameter_count, expected_dense + config.d_mem)
        self.assertIn('sparse_params', model.extra_repr())

    def test_gradient_reaches_memory_and_sparse_rows(self):
        model = Engram(tiny_config(zero_init_output=False))
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        out = model(hidden, input_ids=ids)
        loss = out.hidden_states.square().mean()
        loss.backward()

        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, msg=f'{name} has no gradient')
            self.assertTrue(torch.isfinite(parameter.grad).all(), msg=name)

        # Only rows addressed by at least one position receive gradient.
        indices = model.prefetch_indices(ids)
        for table in range(model.num_tables):
            used_rows = torch.zeros(53, dtype=torch.bool)
            used_rows[torch.unique(indices[..., table])] = True
            self.assertTrue(bool(used_rows.any()))
            unused = ~used_rows
            self.assertEqual(
                model.tables.grad[table][unused].abs().sum().item(), 0.0,
                msg=f'table {table} has gradient on unused rows',
            )
        self.assertGreater(model.tables.grad.abs().sum().item(), 0.0)

    def test_zero_init_gradient_flow(self):
        model = Engram(tiny_config(zero_init_output=True))
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        loss = model(hidden, input_ids=ids).hidden_states.square().mean()
        loss.backward()
        # W_V receives gradient through the identity path, but the tables sit
        # behind the zero W_V, so at step 0 they are untouched.
        self.assertGreater(model.w_v.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(model.tables.grad.abs().sum().item(), 0.0)
        # The conv sees a zero input at init and only starts learning next step.
        self.assertEqual(model.conv.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(model.w_k[0].weight.grad.abs().sum().item(), 0.0)

        # Once W_V is non-zero, the tables, W_K and the conv get gradients too.
        model.zero_grad()
        with torch.no_grad():
            model.w_v.weight.normal_(0, 0.02)
        loss = model(hidden, input_ids=ids).hidden_states.square().mean()
        loss.backward()
        self.assertGreater(model.tables.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.w_k[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.conv.weight.grad.abs().sum().item(), 0.0)

    def test_multi_branch(self):
        model = Engram(tiny_config(num_branches=3, zero_init_output=False))
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(3, B, L, D)
        out = model(hidden, input_ids=ids)
        self.assertEqual(out.hidden_states.shape, (3, B, L, D))
        self.assertEqual(out.gate.shape, (3, B, L))
        self.assertEqual(out.indices.shape, (B, L, model.num_tables))
        # Branches share one table and one W_V, but have independent W_K/gates.
        self.assertTrue(all(model.w_k[i] is not model.w_k[j] for i in range(3) for j in range(i + 1, 3)))
        self.assertFalse(torch.equal(out.gate[0], out.gate[1]))
        self.assertFalse(torch.equal(out.hidden_states[0], out.hidden_states[1]))

        with self.assertRaises(ValueError):
            model(torch.randn(B, L, D), input_ids=ids)

    def test_short_and_padded_sequences(self):
        model = Engram(tiny_config())
        for length in (1, 2, 3):
            ids = torch.randint(1, 47, (B, length))
            hidden = torch.randn(B, length, D)
            out = model(hidden, input_ids=ids)
            self.assertEqual(out.hidden_states.shape, (B, length, D))
            self.assertEqual(out.indices.shape, (B, length, 4))

    def test_shape_errors(self):
        model = Engram(tiny_config())
        ids = torch.randint(1, 47, (B, L))
        with self.assertRaises(ValueError):
            model(torch.randn(B, L, D + 1), input_ids=ids)
        with self.assertRaises(ValueError):
            model(torch.randn(B, L, D))
        with self.assertRaises(ValueError):
            model(torch.randn(B, L, D), input_ids=ids[:, :-1])


class TestEngramStreaming(unittest.TestCase):
    def test_streaming_matches_full_forward(self):
        torch.manual_seed(0)
        model = Engram(tiny_config(zero_init_output=False))
        model.eval()
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        with torch.no_grad():
            full = model(hidden, input_ids=ids).hidden_states
            state = model.init_state(B)
            steps = []
            for t in range(L):
                step = model.forward_step(hidden[:, t], ids[:, t], state)
                steps.append(step.hidden_states)
                state = step.state
        streamed = torch.stack(steps, dim=1)
        self.assertTrue(
            torch.allclose(streamed, full, atol=1e-5),
            msg=f'streaming max diff {(streamed - full).abs().max().item()}',
        )

    def test_streaming_multi_branch(self):
        torch.manual_seed(0)
        model = Engram(tiny_config(num_branches=2, zero_init_output=False))
        model.eval()
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(2, B, L, D)
        with torch.no_grad():
            full = model(hidden, input_ids=ids).hidden_states
            state = model.init_state(B)
            steps = []
            for t in range(L):
                step = model.forward_step(hidden[:, :, t], ids[:, t], state)
                steps.append(step.hidden_states)
                state = step.state
        streamed = torch.stack(steps, dim=2)
        self.assertTrue(torch.allclose(streamed, full, atol=1e-5))

    def test_init_state_shapes(self):
        model = Engram(tiny_config(zero_init_output=False))
        state = model.init_state(3)
        self.assertEqual(state.conv_v.shape, (1, 3, model._conv_pad, D))
        self.assertEqual(state.past_ids.shape, (3, model.config.max_order - 1))
        self.assertTrue(bool((state.past_ids == model.config.pad_id).all()))
        self.assertEqual(state.past_ids.dtype, torch.long)


class TestEngramOffload(unittest.TestCase):
    def test_tables_stay_on_host_across_dtype_conversion(self):
        model = Engram(tiny_config(), offload_tables=True)
        self.assertTrue(model.is_offloaded)
        self.assertFalse(model.tables.requires_grad)
        self.assertEqual(model.tables.device.type, 'cpu')
        model = model.double()
        # The host table must not follow the module dtype/device.
        self.assertEqual(model.tables.dtype, torch.float32)
        self.assertEqual(model.tables.device.type, 'cpu')
        self.assertEqual(model.w_v.weight.dtype, torch.float64)

    def test_offload_identity_initialization(self):
        model = Engram(tiny_config(zero_init_output=True), offload_tables=True)
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        out = model(hidden, input_ids=ids)
        self.assertTrue(torch.equal(out.hidden_states, hidden))
        self.assertEqual(model.host_parameter_bytes, model.tables.numel() * 4)

    def test_offload_matches_device_gather(self):
        torch.manual_seed(0)
        reference = Engram(tiny_config(zero_init_output=False))
        torch.manual_seed(0)
        offloaded = Engram(tiny_config(zero_init_output=False), offload_tables=True)
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        with torch.no_grad():
            expected = reference(hidden, input_ids=ids).hidden_states
            actual = offloaded(hidden, input_ids=ids).hidden_states
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_prefetch_matches_lookup_and_forward(self):
        model = Engram(tiny_config(zero_init_output=False), offload_tables=True)
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        indices = model.prefetch_indices(ids)
        prefetched = model.prefetch_embeddings(indices)
        self.assertTrue(torch.equal(prefetched.wait(), model.lookup(indices)))
        via_lookup = model(hidden, indices=indices)
        via_prefetch = model(hidden, indices=indices, memory=model.prefetch_embeddings(indices))
        self.assertTrue(torch.equal(via_lookup.hidden_states, via_prefetch.hidden_states))

    def test_offloaded_table_gets_no_gradient(self):
        model = Engram(tiny_config(), offload_tables=True)
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        model(hidden, input_ids=ids).hidden_states.square().mean().backward()
        self.assertIsNone(model.tables.grad)
        self.assertGreater(model.w_v.weight.grad.abs().sum().item(), 0.0)


class TestEngramTraining(unittest.TestCase):
    def test_optimizer_updates_and_reduces_loss(self):
        torch.manual_seed(0)
        config = tiny_config(zero_init_output=False)
        model = Engram(config)

        # Paper settings are exposed, but torch.optim does not read
        # ``lr_multiplier``; callers apply it themselves.
        self.assertEqual(model.embedding_parameters(), [model.tables])
        groups = model.engram_parameter_groups(lr_multiplier=5.0, weight_decay=0.0)
        self.assertEqual(groups[0]['params'], [model.tables])
        self.assertEqual(groups[0]['lr_multiplier'], 5.0)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        ids = torch.randint(0, config.vocab_size, (4, 7))
        hidden = torch.randn(4, 7, D)
        target = torch.randn(4, 7, D)
        before_tables = model.tables.detach().clone()
        before_w_v = model.w_v.weight.detach().clone()
        before_conv = model.conv.weight.detach().clone()
        before_w_k = model.w_k[0].weight.detach().clone()

        with torch.no_grad():
            initial = (
                (model(hidden, input_ids=ids).hidden_states - target) ** 2
            ).mean().item()

        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            loss = (
                (model(hidden, input_ids=ids).hidden_states - target) ** 2
            ).mean()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            final = (
                (model(hidden, input_ids=ids).hidden_states - target) ** 2
            ).mean().item()

        self.assertLess(final, initial * 0.9)
        self.assertFalse(torch.equal(model.tables, before_tables))
        self.assertFalse(torch.equal(model.w_v.weight, before_w_v))
        self.assertFalse(torch.equal(model.conv.weight, before_conv))
        self.assertFalse(torch.equal(model.w_k[0].weight, before_w_k))

    def test_tables_receive_gradient_on_first_step(self):
        torch.manual_seed(0)
        model = Engram(tiny_config(zero_init_output=False))
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        model(hidden, input_ids=ids).hidden_states.square().mean().backward()
        self.assertIsNotNone(model.tables.grad)
        self.assertGreater(model.tables.grad.abs().sum().item(), 0.0)

    def test_embedding_group_only_contains_tables(self):
        model = Engram(tiny_config())
        self.assertEqual(model.embedding_parameters(), [model.tables])
        dense_ids = {id(p) for p in model.parameters()} - {id(model.tables)}
        for group in model.engram_parameter_groups():
            self.assertEqual(len(group['params']), 1)
            self.assertIs(group['params'][0], model.tables)
        self.assertGreater(len(dense_ids), 0)


if __name__ == '__main__':
    unittest.main()
