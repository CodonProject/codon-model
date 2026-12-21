'''
Tests for Engram training-time activation offload.

The offload hook copies saved-for-backward activations to pinned host memory
and restores them during backward. These tests check config validation, CPU
no-op behaviour, forward/backward parity with the resident path (dense,
chunked, multi-branch, host-offloaded tables and sparse table gradients) and
that tensors are actually routed through the offload stream.

Run: python -m pytest test/test_engram_offload.py -q
'''
import os
import sys
import unittest

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch

from codon.block.engram import Engram, EngramConfig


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


def pair(seed: int, **kwargs):
    '''Two identically-initialised Engram modules: resident and offloading.'''
    torch.manual_seed(seed)
    resident = Engram(tiny_config(**kwargs))
    torch.manual_seed(seed)
    offloading = Engram(
        tiny_config(
            activation_offload=True,
            activation_offload_min_bytes=1,
            **kwargs,
        )
    )
    return resident, offloading


def run(model, hidden, ids, grad_out):
    device = model.w_v.weight.device
    hidden = hidden.to(device)
    ids = ids.to(device)
    grad_out = grad_out.to(device)
    model.zero_grad(set_to_none=True)
    input_ = hidden.clone().requires_grad_(True)
    out = model(input_, input_ids=ids).hidden_states
    (out * grad_out).sum().backward()
    return out.detach(), {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def compare_grads(testcase, expected, actual, atol=1e-6, rtol=1e-5):
    testcase.assertEqual(set(expected), set(actual))
    for name, expected_grad in expected.items():
        actual_grad = actual[name]
        if expected_grad.is_sparse:
            expected_grad = expected_grad.to_dense()
            actual_grad = actual_grad.to_dense()
        testcase.assertTrue(
            torch.allclose(actual_grad, expected_grad, atol=atol, rtol=rtol),
            f'gradient mismatch for {name}: max diff '
            f'{(actual_grad - expected_grad).abs().max().item()}',
        )


class TestActivationOffloadConfig(unittest.TestCase):
    def test_defaults_and_validation(self):
        config = EngramConfig(vocab_size=47, hidden_size=D)
        self.assertFalse(config.activation_offload)
        self.assertEqual(config.activation_offload_min_bytes, 1 << 20)
        with self.assertRaises(ValueError):
            EngramConfig(
                vocab_size=47, hidden_size=D, activation_offload_min_bytes=-1
            )

    def test_cpu_is_noop_without_saved_activations(self):
        torch.manual_seed(0)
        reference, offloading = pair(0, zero_init_output=False)
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        grad_out = torch.randn(B, L, D)
        expected, expected_grads = run(reference, hidden, ids, grad_out)
        actual, actual_grads = run(offloading, hidden, ids, grad_out)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        compare_grads(self, expected_grads, actual_grads)
        self.assertEqual(offloading._activation_offload_count, 0)

    def test_threshold_skips_small_tensors(self):
        torch.manual_seed(0)
        reference, offloading = pair(0, zero_init_output=False)
        offloading.config.activation_offload_min_bytes = 1 << 40
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        grad_out = torch.randn(B, L, D)
        expected, expected_grads = run(reference, hidden, ids, grad_out)
        actual, actual_grads = run(offloading, hidden, ids, grad_out)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        compare_grads(self, expected_grads, actual_grads)
        self.assertEqual(offloading._activation_offload_count, 0)


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class TestActivationOffloadCuda(unittest.TestCase):
    def test_forward_backward_matches_resident(self):
        reference, offloading = pair(0, zero_init_output=False)
        reference = reference.cuda()
        offloading = offloading.cuda()
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        grad_out = torch.randn(B, L, D)
        expected, expected_grads = run(reference, hidden, ids, grad_out)
        actual, actual_grads = run(offloading, hidden, ids, grad_out)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        compare_grads(self, expected_grads, actual_grads)
        self.assertGreater(offloading._activation_offload_count, 0)
        # Parameters must stay on the accelerator and remain usable.
        self.assertTrue(offloading.tables.is_cuda)
        self.assertIsNotNone(offloading.tables.grad)

    def test_chunked_and_multi_branch(self):
        reference, offloading = pair(
            1, zero_init_output=False, memory_chunk_size=3, num_branches=2
        )
        reference = reference.cuda()
        offloading = offloading.cuda()
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(2, B, L, D)
        grad_out = torch.randn(2, B, L, D)
        expected, expected_grads = run(reference, hidden, ids, grad_out)
        actual, actual_grads = run(offloading, hidden, ids, grad_out)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        compare_grads(self, expected_grads, actual_grads)
        self.assertGreater(offloading._activation_offload_count, 0)

    def test_host_offloaded_tables_with_activation_offload(self):
        torch.manual_seed(2)
        reference = Engram(
            tiny_config(zero_init_output=False), offload_tables=True
        ).cuda()
        torch.manual_seed(2)
        offloading = Engram(
            tiny_config(
                zero_init_output=False,
                activation_offload=True,
                activation_offload_min_bytes=1,
            ),
            offload_tables=True,
        ).cuda()
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        grad_out = torch.randn(B, L, D)
        expected, expected_grads = run(reference, hidden, ids, grad_out)
        actual, actual_grads = run(offloading, hidden, ids, grad_out)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        compare_grads(self, expected_grads, actual_grads)
        self.assertEqual(offloading.tables.device.type, 'cpu')
        self.assertIsNone(offloading.tables.grad)
        self.assertGreater(offloading._activation_offload_count, 0)

    def test_sparse_table_gradients(self):
        reference, offloading = pair(
            3, zero_init_output=False, sparse_grad=True
        )
        reference = reference.cuda()
        offloading = offloading.cuda()
        ids = torch.randint(1, 47, (B, L))
        hidden = torch.randn(B, L, D)
        grad_out = torch.randn(B, L, D)
        expected, expected_grads = run(reference, hidden, ids, grad_out)
        actual, actual_grads = run(offloading, hidden, ids, grad_out)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        compare_grads(self, expected_grads, actual_grads)
        self.assertTrue(actual_grads['tables'].is_sparse)
        self.assertGreater(offloading._activation_offload_count, 0)

    def test_offload_count_scales_with_saved_tensors(self):
        _, model = pair(4, zero_init_output=False)
        model = model.cuda()
        ids = torch.randint(1, 47, (B, L), device='cuda')
        hidden = torch.randn(B, L, D, device='cuda')
        out = model(hidden, input_ids=ids).hidden_states
        self.assertGreater(model._activation_offload_count, 0)
        # Returned activations are untouched and live on the accelerator.
        self.assertTrue(out.is_cuda)
        out.square().mean().backward()


if __name__ == '__main__':
    unittest.main()
