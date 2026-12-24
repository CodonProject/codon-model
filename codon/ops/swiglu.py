"""Fused SwiGLU forward/backward kernels (Triton).

Replaces the eager sequence used by ``SwiGLU``::

    out, gate = torch.split(x, x.size(-1) // 2, dim=-1)
    y = out * silu(gate)

with a single Triton kernel in the forward pass and a single kernel in the
backward pass.  The gate/up halves would otherwise be materialised as separate
``silu(gate)`` and product tensors; the fused kernel reads ``x`` once and writes
only the result.

Only used when eligible: CUDA tensors, bf16/fp32, contiguous input whose last
dimension is the split dimension and even.  fp16 keeps the eager path because
``_safe_product`` in :mod:`codon.block.activation` applies an overflow guard
there.  CPU, non-contiguous input, torch.compile tracing and export keep the
eager path.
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
    def _swiglu_fwd_kernel(
        X, Y,
        HALF: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < HALF
        base = row * (2 * HALF)
        a = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(X + base + cols + HALF, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(b)
        y = a * b * s
        tl.store(Y + row * HALF + cols, y, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        X, G, GX,
        HALF: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < HALF
        base = row * (2 * HALF)
        out_base = row * HALF
        a = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(X + base + cols + HALF, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + out_base + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(b)
        da = g * s * b
        db = g * a * s * (1.0 + b * (1.0 - s))
        tl.store(GX + base + cols, da, mask=mask)
        tl.store(GX + base + cols + HALF, db, mask=mask)


def fused_swiglu_eligible(x: torch.Tensor, dim: int = -1) -> bool:
    """Whether the fused Triton SwiGLU kernel can process ``x``."""
    if os.environ.get('CODON_DISABLE_FUSED_SWIGLU', '').strip().lower() in ('1', 'true', 'yes'):
        return False
    if not _HAS_TRITON:
        return False
    if not x.is_cuda:
        return False
    if x.dtype not in (torch.bfloat16, torch.float32):
        return False
    if not x.is_contiguous():
        return False
    if x.ndim == 0 or x.numel() == 0:
        return False
    if dim < 0:
        dim += x.ndim
    if dim != x.ndim - 1:
        return False
    last = x.size(-1)
    if last < 2 or last % 2 != 0:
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


def _launch_forward(x: torch.Tensor, out: torch.Tensor) -> None:
    half = x.size(-1) // 2
    rows = x.numel() // x.size(-1)
    block = min(triton.next_power_of_2(half), 2048)
    grid = (rows, triton.cdiv(half, block))
    _swiglu_fwd_kernel[grid](x, out, HALF=half, BLOCK=block, num_warps=4)


def _launch_backward(x: torch.Tensor, grad: torch.Tensor, grad_x: torch.Tensor) -> None:
    half = x.size(-1) // 2
    rows = x.numel() // x.size(-1)
    block = min(triton.next_power_of_2(half), 2048)
    grid = (rows, triton.cdiv(half, block))
    _swiglu_bwd_kernel[grid](x, grad, grad_x, HALF=half, BLOCK=block, num_warps=4)


class _FusedSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((*x.shape[:-1], x.size(-1) // 2), dtype=x.dtype, device=x.device)
        _launch_forward(x, out)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        g = grad_out.contiguous() if not grad_out.is_contiguous() else grad_out
        grad_x = torch.empty_like(x)
        _launch_backward(x, g, grad_x)
        return grad_x


def fused_swiglu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Apply SwiGLU with the fused Triton kernel.

    The caller checks :func:`fused_swiglu_eligible`; ``dim`` is only accepted
    for interface symmetry and must resolve to the last dimension.
    """
    if dim < 0:
        dim += x.ndim
    if dim != x.ndim - 1:
        raise ValueError(f'fused_swiglu only supports the last dimension, got dim={dim}')
    return _FusedSwiGLUFunction.apply(x)
