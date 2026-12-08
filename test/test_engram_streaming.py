"""Streaming decode (EngramState / forward_step) consistency tests."""

import unittest

import torch

from codon.block.engram import Engram, EngramConfig


def tiny_config(**overrides):
    kwargs = dict(
        vocab_size=37,
        hidden_size=16,
        ngram_orders=(2, 3),
        num_heads=2,
        head_dim=4,
        table_size=23,
        zero_init_output=False,
    )
    kwargs.update(overrides)
    return EngramConfig(**kwargs)


def _run_streaming(model, hidden, ids, document_ids=None):
    batch = hidden.shape[1] if hidden.dim() == 4 else hidden.shape[0]
    state = model.init_state(batch, device=hidden.device, dtype=hidden.dtype)
    outs, gates = [], []
    for t in range(ids.shape[1]):
        doc = None if document_ids is None else document_ids[:, t]
        step = model.forward_step(
            hidden[..., t, :].contiguous() if hidden.dim() == 3 else hidden[:, t],
            ids[:, t],
            state,
            document_ids=doc,
        )
        outs.append(step.hidden_states)
        gates.append(step.gate)
        state = step.state
    return torch.stack(outs, dim=-2), torch.stack(gates, dim=-2), state


class TestStreamingBasics(unittest.TestCase):
    def test_streaming_matches_full_forward_single_branch(self):
        torch.manual_seed(0)
        model = Engram(tiny_config())
        ids = torch.randint(0, 37, (3, 12))
        hidden = torch.randn(3, 12, 16)
        full = model(hidden, input_ids=ids).hidden_states
        streamed, _, state = _run_streaming(model, hidden, ids)
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5, rtol=1e-4))
        self.assertTrue(
            torch.equal(state.past_ids, ids[:, -(model.config.max_order - 1):])
        )

    def test_streaming_matches_full_forward_multi_branch(self):
        torch.manual_seed(1)
        model = Engram(tiny_config(num_branches=3))
        ids = torch.randint(0, 37, (2, 9))
        hidden = torch.randn(3, 2, 9, 16)
        full = model(hidden, input_ids=ids).hidden_states
        state = model.init_state(2, dtype=hidden.dtype)
        outs = []
        for t in range(9):
            step = model.forward_step(hidden[:, :, t, :].contiguous(), ids[:, t], state)
            outs.append(step.hidden_states)
            state = step.state
        streamed = torch.stack(outs, dim=2)
        self.assertEqual(full.shape, (3, 2, 9, 16))
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5, rtol=1e-4))

    def test_step_input_ids_accepts_b_column(self):
        torch.manual_seed(2)
        model = Engram(tiny_config())
        ids = torch.randint(0, 37, (2, 5))
        hidden = torch.randn(2, 5, 16)
        state = model.init_state(2)
        full = model(hidden, input_ids=ids).hidden_states
        outs = []
        for t in range(5):
            step = model.forward_step(hidden[:, t], ids[:, t:t + 1], state)
            outs.append(step.hidden_states)
            state = step.state
        self.assertTrue(
            torch.allclose(full, torch.stack(outs, dim=1), atol=1e-5, rtol=1e-4)
        )


class TestStreamingDocumentBoundaries(unittest.TestCase):
    def test_document_switch_matches_packed_forward(self):
        torch.manual_seed(3)
        model = Engram(tiny_config())
        left, right = 6, 5
        ids = torch.randint(0, 37, (2, left + right))
        doc_ids = torch.cat(
            [torch.zeros(2, left, dtype=torch.long), torch.ones(2, right, dtype=torch.long)],
            dim=1,
        )
        hidden = torch.randn(2, left + right, 16)

        packed = model(hidden, input_ids=ids, document_ids=doc_ids).hidden_states
        state = model.init_state(2)
        outs = []
        for t in range(left + right):
            step = model.forward_step(
                hidden[:, t], ids[:, t], state, document_ids=doc_ids[:, t]
            )
            outs.append(step.hidden_states)
            state = step.state
        streamed = torch.stack(outs, dim=1)
        self.assertTrue(torch.allclose(packed, streamed, atol=1e-5, rtol=1e-4))

    def test_document_switch_equals_fresh_start(self):
        torch.manual_seed(4)
        model = Engram(tiny_config())
        warmup, doc = 5, 6
        ids = torch.randint(0, 37, (1, doc))
        hidden = torch.randn(1, doc, 16)

        fresh = model(hidden, input_ids=ids).hidden_states

        state = model.init_state(1)
        for _ in range(warmup):
            state = model.forward_step(
                torch.randn(1, 16), torch.randint(0, 37, (1,)), state,
                document_ids=torch.zeros(1, dtype=torch.long),
            ).state
        outs = []
        for t in range(doc):
            step = model.forward_step(
                hidden[:, t], ids[:, t], state,
                document_ids=torch.ones(1, dtype=torch.long),
            )
            outs.append(step.hidden_states)
            state = step.state
        streamed = torch.stack(outs, dim=1)
        self.assertTrue(torch.allclose(fresh, streamed, atol=1e-5, rtol=1e-4))


class TestStreamingEdgeCases(unittest.TestCase):
    def test_long_single_batch(self):
        torch.manual_seed(5)
        model = Engram(tiny_config())
        ids = torch.randint(0, 37, (1, 200))
        hidden = torch.randn(1, 200, 16)
        full = model(hidden, input_ids=ids).hidden_states
        streamed, _, _ = _run_streaming(model, hidden, ids)
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5, rtol=1e-4))

    def test_single_token_sequence(self):
        torch.manual_seed(6)
        model = Engram(tiny_config())
        ids = torch.randint(0, 37, (2, 1))
        hidden = torch.randn(2, 1, 16)
        full = model(hidden, input_ids=ids).hidden_states
        streamed, _, _ = _run_streaming(model, hidden, ids)
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5, rtol=1e-4))

    def test_multi_branch_single_token(self):
        torch.manual_seed(7)
        model = Engram(tiny_config(num_branches=2))
        ids = torch.randint(0, 37, (3, 1))
        hidden = torch.randn(2, 3, 1, 16)
        full = model(hidden, input_ids=ids).hidden_states
        state = model.init_state(3)
        step = model.forward_step(hidden[:, :, 0, :].contiguous(), ids[:, 0], state)
        self.assertTrue(
            torch.allclose(full[:, :, 0], step.hidden_states, atol=1e-5, rtol=1e-4)
        )


if __name__ == '__main__':
    unittest.main()
