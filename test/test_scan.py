import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import unittest
from unittest import mock

import torch

from codon.ops.scan import (
    HAS_TRITON,
    linear_recurrence_scan,
    linear_recurrence_scan_reference,
    parallel_scan,
    parallel_scan_reference,
)
from codon.ops.scan import _torch_linear_recurrence_scan

HAS_CUDA_TRITON = HAS_TRITON and torch.cuda.is_available()


def _affine_inputs(L, D, batch=(), device='cpu', dtype=torch.float32, s0=True, a_broadcast=False):
    torch.manual_seed(0)
    shape = tuple(batch) + (L, D)
    a = (torch.rand(shape, device=device) * 0.9).to(dtype)
    if a_broadcast:
        a = a[..., :1].contiguous()
    b = torch.randn(shape, device=device).to(dtype)
    s = torch.randn(tuple(batch) + (D,), device=device).to(dtype) if s0 else None
    return a, b, s


def _linear_inputs(N, Dk, Dv, batch=(), device='cpu', dtype=torch.float32, s0=True):
    torch.manual_seed(0)
    scale = 1.0 / (Dk ** 0.5)
    A = (torch.randn(tuple(batch) + (N, Dk, Dk), device=device) * (0.5 * scale)).to(dtype)
    B = (torch.randn(tuple(batch) + (N, Dk, Dv), device=device) * 0.5).to(dtype)
    S = torch.randn(tuple(batch) + (Dk, Dv), device=device).to(dtype) if s0 else None
    return A, B, S


class TestParallelScan(unittest.TestCase):
    def test_matches_reference_cpu(self):
        for L, D, batch, s0, a_bc in [
            (37, 16, (), True, False),
            (37, 16, (), False, False),
            (37, 16, (), True, True),
            (1, 1, (), True, False),
            (5, 7, (2, 3), True, False),
        ]:
            with self.subTest(L=L, D=D, batch=batch, s0=s0, a_bc=a_bc):
                a, b, s = _affine_inputs(L, D, batch, s0=s0, a_broadcast=a_bc)
                out = parallel_scan(a, b, s, backend='torch')
                ref = parallel_scan_reference(a, b, s)
                self.assertLess((out - ref).abs().max().item(), 1e-6)

    @unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
    def test_triton_matches_reference_forward(self):
        for L, D, batch, s0, a_bc in [
            (100, 32, (), True, False),
            (100, 32, (), False, False),
            (100, 32, (), True, True),
            (1, 1, (), True, False),
            (17, 300, (), True, False),     # D > BLOCK_D: several D tiles
            (130, 64, (2, 3), True, False),  # L not a multiple of BLOCK_L, batched
            (64, 128, (), True, True),
        ]:
            with self.subTest(L=L, D=D, batch=batch, s0=s0, a_bc=a_bc):
                a, b, s = _affine_inputs(L, D, batch, device='cuda', s0=s0, a_broadcast=a_bc)
                out = parallel_scan(a, b, s, backend='triton')
                ref = parallel_scan_reference(a, b, s)
                self.assertLess((out - ref).abs().max().item(), 1e-5)
                self.assertEqual(out.dtype, b.dtype)

    def test_backward_matches_reference_cpu(self):
        for a_bc in (False, True):
            with self.subTest(a_bc=a_bc):
                a, b, s = _affine_inputs(23, 9, (2,), s0=True, a_broadcast=a_bc)
                grad = torch.randn_like(parallel_scan_reference(a, b, s))
                a1, b1, s1 = [t.clone().requires_grad_(True) for t in (a, b, s)]
                (parallel_scan_reference(a1, b1, s1) * grad).sum().backward()
                a2, b2, s2 = [t.clone().requires_grad_(True) for t in (a, b, s)]
                (parallel_scan(a2, b2, s2, backend='torch') * grad).sum().backward()
                for x, y in ((a1.grad, a2.grad), (b1.grad, b2.grad), (s1.grad, s2.grad)):
                    self.assertLess((x - y).abs().max().item(), 1e-5)

    @unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
    def test_triton_backward_matches_reference(self):
        for L, D, batch, a_bc in [(100, 32, (), False), (100, 32, (), True), (130, 64, (2,), False), (17, 300, (), True)]:
            with self.subTest(L=L, D=D, batch=batch, a_bc=a_bc):
                a, b, s = _affine_inputs(L, D, batch, device='cuda', s0=True, a_broadcast=a_bc)
                grad = torch.randn(batch + (L, D), device='cuda')
                a1, b1, s1 = [t.clone().requires_grad_(True) for t in (a, b, s)]
                (parallel_scan_reference(a1, b1, s1) * grad).sum().backward()
                a2, b2, s2 = [t.clone().requires_grad_(True) for t in (a, b, s)]
                (parallel_scan(a2, b2, s2, backend='triton') * grad).sum().backward()
                for x, y in ((a1.grad, a2.grad), (b1.grad, b2.grad), (s1.grad, s2.grad)):
                    self.assertLess((x - y).abs().max().item(), 1e-4)

    @unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
    def test_bf16_forward(self):
        a, b, s = _affine_inputs(100, 32, device='cuda', s0=True, dtype=torch.bfloat16)
        out = parallel_scan(a, b, s, backend='triton')
        ref = parallel_scan_reference(a.float(), b.float(), s.float())
        self.assertLess((out.float() - ref).abs().max().item(), 5e-2)
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_gradcheck_cpu(self):
        torch.manual_seed(1)
        a = (torch.rand(6, 3, dtype=torch.float64) * 0.8).requires_grad_(True)
        b = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
        s = torch.randn(3, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(lambda a, b, s: parallel_scan(a, b, s), (a, b, s))
        )

    def test_triton_backend_requires_cuda(self):
        a, b, _ = _affine_inputs(4, 2)
        with self.assertRaises(RuntimeError):
            parallel_scan(a, b, backend='triton')

    def test_empty_length(self):
        a = torch.empty(0, 4)
        b = torch.empty(0, 4)
        out = parallel_scan(a, b)
        self.assertEqual(tuple(out.shape), (0, 4))
        out = parallel_scan_reference(a, b)
        self.assertEqual(tuple(out.shape), (0, 4))

    def test_exporting_falls_back_to_torch(self):
        a, b, s = _affine_inputs(8, 4, s0=True)
        with mock.patch('codon.ops.scan.is_exporting', return_value=True):
            out = parallel_scan(a, b, s, backend='triton')
        ref = parallel_scan_reference(a, b, s)
        self.assertLess((out - ref).abs().max().item(), 1e-6)

    def test_torch_jit_trace(self):
        a, b, s = _affine_inputs(5, 4, s0=True)
        traced = torch.jit.trace(lambda a, b: parallel_scan(a, b), (a, b))
        self.assertLess((traced(a, b) - parallel_scan_reference(a, b)).abs().max().item(), 1e-6)


class TestLinearRecurrenceScan(unittest.TestCase):
    def test_matches_reference_cpu(self):
        for N, Dk, Dv, batch, s0 in [
            (5, 8, 6, (), True),
            (1, 4, 4, (), True),
            (5, 8, 6, (), False),
            (9, 7, 13, (2, 3), True),
        ]:
            with self.subTest(N=N, Dk=Dk, Dv=Dv, batch=batch, s0=s0):
                A, B, S = _linear_inputs(N, Dk, Dv, batch, s0=s0)
                P, Sf = linear_recurrence_scan(A, B, S, backend='torch')
                Pr, Sr = linear_recurrence_scan_reference(A, B, S)
                self.assertLess((P - Pr).abs().max().item(), 1e-5)
                self.assertLess((Sf - Sr).abs().max().item(), 1e-5)
                P2, S2 = _torch_linear_recurrence_scan(A, B, S)
                self.assertLess((P2 - Pr).abs().max().item(), 1e-5)
                self.assertLess((S2 - Sr).abs().max().item(), 1e-5)

    def test_chunk_ops_use_scan(self):
        import codon.ops.attn_cuda.gdn as gdn
        import codon.ops.attn_cuda.kda as kda
        self.assertIs(gdn.linear_recurrence_scan, linear_recurrence_scan)
        self.assertIs(kda.linear_recurrence_scan, linear_recurrence_scan)

    @unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
    def test_triton_forward_matches_reference(self):
        for N, Dk, Dv, batch, s0 in [
            (1, 16, 16, (), True),
            (7, 24, 20, (), True),        # non-power-of-two Dk / Dv
            (33, 64, 128, (2,), True),     # N not a multiple of a power of two, Dv > BLOCK_V
            (8, 128, 128, (), False),
            (5, 32, 32, (2, 3), True),
        ]:
            with self.subTest(N=N, Dk=Dk, Dv=Dv, batch=batch, s0=s0):
                A, B, S = _linear_inputs(N, Dk, Dv, batch, device='cuda', s0=s0)
                P, Sf = linear_recurrence_scan(A, B, S, backend='triton')
                Pr, Sr = linear_recurrence_scan_reference(A, B, S)
                self.assertLess((P - Pr).abs().max().item(), 1e-4)
                self.assertLess((Sf - Sr).abs().max().item(), 1e-4)
                self.assertEqual(P.dtype, A.dtype)

    def test_backward_matches_reference_cpu(self):
        A, B, S = _linear_inputs(6, 8, 5, (2,), s0=True)
        gP, gS = torch.randn(2, 6, 8, 5), torch.randn(2, 8, 5)
        A1, B1, S1 = [t.clone().requires_grad_(True) for t in (A, B, S)]
        P, Sf = linear_recurrence_scan_reference(A1, B1, S1)
        ((P * gP).sum() + (Sf * gS).sum()).backward()
        A2, B2, S2 = [t.clone().requires_grad_(True) for t in (A, B, S)]
        P, Sf = linear_recurrence_scan(A2, B2, S2, backend='torch')
        ((P * gP).sum() + (Sf * gS).sum()).backward()
        for x, y in ((A1.grad, A2.grad), (B1.grad, B2.grad), (S1.grad, S2.grad)):
            self.assertLess((x - y).abs().max().item(), 1e-5)

    @unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
    def test_triton_backward_matches_reference(self):
        for N, Dk, Dv, batch in [(6, 24, 20, ()), (9, 64, 128, (2,)), (4, 16, 16, (2, 3))]:
            with self.subTest(N=N, Dk=Dk, Dv=Dv, batch=batch):
                A, B, S = _linear_inputs(N, Dk, Dv, batch, device='cuda', s0=True)
                gP = torch.randn(batch + (N, Dk, Dv), device='cuda')
                gS = torch.randn(batch + (Dk, Dv), device='cuda')
                A1, B1, S1 = [t.clone().requires_grad_(True) for t in (A, B, S)]
                P, Sf = linear_recurrence_scan_reference(A1, B1, S1)
                ((P * gP).sum() + (Sf * gS).sum()).backward()
                A2, B2, S2 = [t.clone().requires_grad_(True) for t in (A, B, S)]
                P, Sf = linear_recurrence_scan(A2, B2, S2, backend='triton')
                ((P * gP).sum() + (Sf * gS).sum()).backward()
                for x, y in ((A1.grad, A2.grad), (B1.grad, B2.grad), (S1.grad, S2.grad)):
                    self.assertLess((x - y).abs().max().item(), 1e-3)

    @unittest.skipUnless(HAS_CUDA_TRITON, 'requires CUDA + Triton')
    def test_bf16_forward(self):
        A, B, S = _linear_inputs(8, 32, 32, device='cuda', s0=True, dtype=torch.bfloat16)
        P, Sf = linear_recurrence_scan(A, B, S, backend='triton')
        Pr, Sr = linear_recurrence_scan_reference(A.float(), B.float(), S.float())
        self.assertLess((P.float() - Pr).abs().max().item(), 0.15)
        self.assertLess((Sf.float() - Sr).abs().max().item(), 0.15)
        self.assertEqual(P.dtype, torch.bfloat16)

    def test_gradcheck_cpu(self):
        torch.manual_seed(2)
        A = (torch.randn(3, 3, 3, dtype=torch.float64) * 0.2).requires_grad_(True)
        B = torch.randn(3, 3, 2, dtype=torch.float64, requires_grad=True)
        S = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda A, B, S: linear_recurrence_scan(A, B, S), (A, B, S)
            )
        )

    def test_triton_backend_requires_cuda(self):
        A, B, _ = _linear_inputs(4, 4, 4)
        with self.assertRaises(RuntimeError):
            linear_recurrence_scan(A, B, backend='triton')

    def test_empty_and_edges(self):
        A, B, S = _linear_inputs(0, 4, 3, (2,), s0=True)
        P, Sf = linear_recurrence_scan(A, B, S)
        self.assertEqual(tuple(P.shape), (2, 0, 4, 3))
        self.assertTrue(torch.equal(Sf, S))
        # zero batch
        A, B, S = _linear_inputs(4, 4, 3, (0,), s0=False)
        P, Sf = linear_recurrence_scan(A, B, S)
        self.assertEqual(tuple(P.shape), (0, 4, 4, 3))
        self.assertEqual(tuple(Sf.shape), (0, 4, 3))

    def test_exporting_falls_back_to_torch(self):
        A, B, S = _linear_inputs(5, 4, 3, s0=True)
        with mock.patch('codon.ops.scan.is_exporting', return_value=True):
            P, Sf = linear_recurrence_scan(A, B, S, backend='triton')
        Pr, Sr = linear_recurrence_scan_reference(A, B, S)
        self.assertLess((P - Pr).abs().max().item(), 1e-6)
        self.assertLess((Sf - Sr).abs().max().item(), 1e-6)

    def test_torch_jit_trace(self):
        A, B, S = _linear_inputs(5, 4, 3, s0=True)
        traced = torch.jit.trace(lambda A, B, S: linear_recurrence_scan(A, B, S), (A, B, S))
        P, Sf = traced(A, B, S)
        Pr, Sr = linear_recurrence_scan_reference(A, B, S)
        self.assertLess((P - Pr).abs().max().item(), 1e-6)
        self.assertLess((Sf - Sr).abs().max().item(), 1e-6)


if __name__ == '__main__':
    unittest.main()
