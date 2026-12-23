"""Tests for the fused Triton RoPE kernel (``codon.ops.rope``).

Covers forward/backward equivalence with the eager formula across shapes and
dtypes, non-contiguous (transposed) q/k layouts, partial-rotary slices, decode
steps at a non-zero start position, eligibility fallbacks, and that an
autocast MHA block keeps half-precision Q/K through RoPE.
"""

import unittest

import torch

from codon.block.embedding import FourierRotaryEmbedding, RotaryEmbedding
from codon.ops.rope import fused_rope, fused_rope_eligible


CUDA = torch.cuda.is_available()
DEVICE = 'cuda' if CUDA else 'cpu'


def _views(rope, x, start_pos):
    """Recreate the broadcast cos/sin tensors the scalar start_pos path uses."""
    seq = x.shape[-2]
    cos = rope.cos_cached[start_pos:start_pos + seq].to(x.dtype)
    sin = rope.sin_cached[start_pos:start_pos + seq].to(x.dtype)
    shape = [1] * (x.ndim - 2) + [seq, -1]
    return cos.view(*shape), sin.view(*shape)


def _eager(rope, x, cos, sin):
    return (x * cos) + (rope._rotate_half(x) * sin)


@unittest.skipUnless(CUDA, 'fused RoPE requires CUDA + Triton')
class TestFusedRoPE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_forward_matches_eager(self):
        cases = [
            ((2, 8, 33, 96), 96, 0),
            ((2, 2, 17, 64), 64, 5),
            ((1, 8, 1, 96), 96, 11),
            ((3, 7, 48), 48, 0),
        ]
        for shape, dim, start in cases:
            rope = RotaryEmbedding(dim, max_len=128).to(DEVICE)
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                x = torch.randn(shape, device=DEVICE, dtype=dtype)
                cos, sin = _views(rope, x, start)
                self.assertTrue(fused_rope_eligible(x, cos, sin))
                out = fused_rope(x, cos, sin)
                ref = _eager(rope, x, cos, sin)
                tol = dict(atol=2e-2, rtol=2e-2) if dtype != torch.float32 else dict(atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(out, ref, **tol)
                # RotaryEmbedding.forward dispatches to the fused path.
                torch.testing.assert_close(rope(x, start_pos=start), ref, **tol)

    def test_backward_matches_eager(self):
        shape = (2, 8, 19, 96)
        rope = RotaryEmbedding(96, max_len=128).to(DEVICE)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(shape, device=DEVICE, dtype=dtype, requires_grad=True)
            grad = torch.randn(shape, device=DEVICE, dtype=dtype)
            cos, sin = _views(rope, x, 3)
            out = fused_rope(x, cos, sin)
            out.backward(grad)
            grad_fused = x.grad.detach()
            x2 = x.detach().clone().requires_grad_(True)
            _eager(rope, x2, cos, sin).backward(grad)
            tol = dict(atol=4e-2, rtol=4e-2) if dtype != torch.float32 else dict(atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(grad_fused, x2.grad, **tol)

    def test_noncontiguous_and_partial_slices(self):
        B, H, T, D = 2, 8, 21, 96
        rope = RotaryEmbedding(D, max_len=128).to(DEVICE)
        # The transposed q/k layout produced by MultiHeadAttention.reshape_q.
        base = torch.randn(B, T, H, D, device=DEVICE)
        q = base.clone().view(B, T, H, D).transpose(1, 2)
        self.assertFalse(q.is_contiguous())
        q1 = q.clone().requires_grad_(True)
        q2 = base.clone().view(B, T, H, D).transpose(1, 2).requires_grad_(True)
        cos, sin = _views(rope, q1, 0)
        self.assertTrue(fused_rope_eligible(q2, cos, sin))
        ref = _eager(rope, q1, cos, sin)
        out = fused_rope(q2, cos, sin)
        torch.testing.assert_close(out, ref)
        grad = torch.randn_like(ref)
        ref.backward(grad)
        out.backward(grad)
        torch.testing.assert_close(q2.grad, q1.grad)

        # Partial rotary: kernel sees a non-contiguous last-dim slice.
        rope_part = RotaryEmbedding(32, max_len=128).to(DEVICE)
        qp = torch.randn(B, H, T, 64, device=DEVICE)
        qp_slice = qp[..., 32:].detach().requires_grad_(True)
        qp_ref = qp[..., 32:].detach().clone().requires_grad_(True)
        cp, sp = _views(rope_part, qp_slice, 0)
        self.assertTrue(fused_rope_eligible(qp_slice, cp, sp))
        out = fused_rope(qp_slice, cp, sp)
        ref = _eager(rope_part, qp_ref, cp, sp)
        torch.testing.assert_close(out, ref)
        grad = torch.randn_like(ref)
        out.backward(grad)
        ref.backward(grad)
        torch.testing.assert_close(qp_slice.grad, qp_ref.grad)

    def test_decode_step_matches_positions_path(self):
        rope = RotaryEmbedding(96, max_len=128).to(DEVICE)
        x = torch.randn(2, 8, 12, 96, device=DEVICE)
        full = rope(x, start_pos=0)
        for step in (0, 5, 11):
            one = rope(x[:, :, step:step + 1], start_pos=step)
            torch.testing.assert_close(one, full[:, :, step:step + 1], atol=1e-6, rtol=1e-6)

    def test_ineligible_cases_fall_back(self):
        rope = RotaryEmbedding(96, max_len=128).to(DEVICE)
        x = torch.randn(2, 8, 10, 96, device=DEVICE)
        # Per-batch positions (cos has B rows) -> eager path.
        positions = torch.stack([
            torch.arange(10, device=DEVICE),
            torch.arange(10, 20, device=DEVICE),
        ])
        cos = rope.cos_cached[positions]
        sin = rope.sin_cached[positions]
        self.assertFalse(fused_rope_eligible(x, cos.unsqueeze(1), sin.unsqueeze(1)))
        out = rope(x, positions=positions)
        expected = RotaryEmbedding(96, max_len=128)(x.cpu(), positions=positions.cpu()).to(DEVICE)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        # CPU tensors never take the CUDA kernel.
        self.assertFalse(fused_rope_eligible(x.cpu(), cos.cpu().unsqueeze(1), sin.cpu().unsqueeze(1)))
        # Multiplier case (x wider than cos) stays eager.
        rope48 = RotaryEmbedding(48, max_len=128).to(DEVICE)
        wide = torch.randn(1, 2, 5, 96, device=DEVICE)
        c, s = _views(rope48, wide, 0)
        self.assertFalse(fused_rope_eligible(wide, c, s))

    def test_fourier_rope_uses_fused_path(self):
        torch.manual_seed(1)
        rope = FourierRotaryEmbedding(32, max_len=64, sigma=0.0).to(DEVICE)
        x = torch.randn(2, 4, 9, 32, device=DEVICE, requires_grad=True)
        cos, sin = _views(rope, x, 0)
        self.assertTrue(fused_rope_eligible(x, cos, sin))
        out = rope(x, start_pos=0)
        ref = _eager(rope, x, cos, sin)
        torch.testing.assert_close(out, ref)

    def test_autocast_mha_keeps_half_precision_through_rope(self):
        from codon.block.attention.mha import MultiHeadAttention
        block = MultiHeadAttention(64, 4, num_kv_heads=2, dropout=0.0).to(DEVICE).train()
        rope = RotaryEmbedding(16, max_len=64).to(DEVICE)
        x = torch.randn(2, 8, 64, device=DEVICE)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            out = block(x, position_emb=rope, embedding_start=0, past_key_value=None)
        self.assertTrue(torch.isfinite(out.output.float()).all())
        self.assertEqual(out.output.dtype, torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
