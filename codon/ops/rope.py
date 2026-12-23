"""Fused RoPE forward/backward kernels (Triton).

Replaces the eager sequence ``(x * cos) + (rotate_half(x) * sin)`` with a single
Triton kernel in both the forward and backward pass.  The layout matches
``codon.block.embedding.BasicRotaryEmbedding``: the last dimension is split
into two halves ``[0, D/2)`` and ``[D/2, D)`` that rotate as pairs.

Only used when eligible: CUDA tensors, fp16/bf16/fp32, even last dim, ``cos``/
``sin`` broadcast across the leading dims (the scalar ``start_pos`` path used by
all training/prefill/decode loops).  Everywhere else (CPU, ``positions=...``
gather path, dtype mismatch, torch.compile tracing) the caller falls back to
the eager formula.
"""

import os
from typing import Optional

import torch

try:  # Triton is optional (CPU-only installs, unsupported platforms).
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - triton missing
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _rope_fwd_kernel(
        X, COS, SIN, OUT,
        T, H,
        sx_b, sx_h, sx_t,
        so_b, so_h, so_t,
        HALF: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = d < HALF
        t = row % T
        bh = row // T
        h = bh % H
        b = bh // H
        xbase = b * sx_b + h * sx_h + t * sx_t
        obase = b * so_b + h * so_h + t * so_t
        cbase = t * (2 * HALF)
        a = tl.load(X + xbase + d, mask=mask, other=0.0).to(tl.float32)
        bb = tl.load(X + xbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(COS + cbase + d, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(SIN + cbase + d, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(COS + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(SIN + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        o1 = a * c1 - bb * s1
        o2 = bb * c2 + a * s2
        tl.store(OUT + obase + d, o1, mask=mask)
        tl.store(OUT + obase + d + HALF, o2, mask=mask)

    @triton.jit
    def _rope_bwd_kernel(
        G, COS, SIN, GX,
        T, H,
        sg_b, sg_h, sg_t,
        sx_b, sx_h, sx_t,
        HALF: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = d < HALF
        t = row % T
        bh = row // T
        h = bh % H
        b = bh // H
        gbase = b * sg_b + h * sg_h + t * sg_t
        xbase = b * sx_b + h * sx_h + t * sx_t
        cbase = t * (2 * HALF)
        g1 = tl.load(G + gbase + d, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G + gbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(COS + cbase + d, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(SIN + cbase + d, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(COS + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(SIN + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        dx1 = g1 * c1 + g2 * s2
        dx2 = -g1 * s1 + g2 * c2
        tl.store(GX + xbase + d, dx1, mask=mask)
        tl.store(GX + xbase + d + HALF, dx2, mask=mask)


def _strides_layout(x: torch.Tensor):
    """Return (B, H, T, D, b_stride, h_stride, t_stride) for 3D/4D x."""
    if x.ndim == 4:
        B, H, T, D = x.shape
        return B, H, T, D, x.stride(0), x.stride(1), x.stride(2)
    B, T, D = x.shape
    return B, 1, T, D, x.stride(0), 0, x.stride(1)


def _block_for(half: int) -> int:
    block = triton.next_power_of_2(half)
    return min(block, 256)


def _out_strides(B: int, H: int, T: int, D: int):
    return H * T * D, T * D, D


def fused_rope_eligible(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Whether the fused Triton kernel can process this (x, cos, sin)."""
    if os.environ.get('CODON_DISABLE_FUSED_ROPE', '').strip().lower() in ('1', 'true', 'yes'):
        return False
    if not _HAS_TRITON:
        return False
    if not (x.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if cos.dtype != x.dtype or sin.dtype != x.dtype:
        return False
    if cos.shape != sin.shape or not cos.is_contiguous() or not sin.is_contiguous():
        return False
    if x.ndim not in (3, 4) or x.stride(-1) != 1:
        return False
    D = cos.shape[-1]
    if D < 2 or D % 2 != 0:
        return False
    if x.shape[-1] != D:
        return False
    if cos.ndim < 2 or cos.shape[-2] <= 0:
        return False
    # Only the broadcast (scalar start_pos) path: no per-batch position rows.
    if any(size != 1 for size in cos.shape[:-2]):
        return False
    T = cos.shape[-2]
    if x.shape[-2] != T:
        return False
    try:
        if torch.compiler.is_compiling():
            return False
    except Exception:
        pass
    try:
        if torch.jit.is_tracing():
            return False
    except Exception:
        pass
    try:
        if torch.onnx.is_in_onnx_export():
            return False
    except Exception:
        pass
    return True


def _launch_forward(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out: torch.Tensor) -> None:
    B, H, T, D, sx_b, sx_h, sx_t = _strides_layout(x)
    half = D // 2
    so_b, so_h, so_t = _out_strides(B, H, T, D)
    block = _block_for(half)
    grid = (B * H * T, triton.cdiv(half, block))
    _rope_fwd_kernel[grid](
        x, cos, sin, out,
        T, H,
        sx_b, sx_h, sx_t,
        so_b, so_h, so_t,
        HALF=half, BLOCK=block,
        num_warps=4,
    )


def _launch_backward(
    grad: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, grad_x: torch.Tensor
) -> None:
    B, H, T, D, sg_b, sg_h, sg_t = _strides_layout(grad)
    half = D // 2
    sx_b, sx_h, sx_t = _out_strides(B, H, T, D)
    block = _block_for(half)
    grid = (B * H * T, triton.cdiv(half, block))
    _rope_bwd_kernel[grid](
        grad, cos, sin, grad_x,
        T, H,
        sg_b, sg_h, sg_t,
        sx_b, sx_h, sx_t,
        HALF=half, BLOCK=block,
        num_warps=4,
    )


class _FusedRotaryFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        _launch_forward(x, cos, sin, out)
        ctx.save_for_backward(cos, sin)
        ctx.x_shape = x.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        g = grad_out.contiguous() if not grad_out.is_contiguous() else grad_out
        grad_x = torch.empty(ctx.x_shape, dtype=g.dtype, device=g.device)
        _launch_backward(g, cos, sin, grad_x)
        return grad_x, None, None


def fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE with the fused Triton kernel (caller checks eligibility)."""
    return _FusedRotaryFunction.apply(x, cos, sin)
