"""Fused residual-add + RMSNorm forward/backward kernels (Triton).

A pre-norm transformer block does::

    hidden = hidden + update
    normed = rms_norm(hidden, weight, eps)

This module fuses both operations so the residual sum is computed once in fp32,
normalised immediately, and only ``hidden + update`` (needed by the next
residual) and ``normed`` are written out.  The backward pass computes the shared
residual gradient once for both inputs plus the norm-weight gradient.

Only used when eligible: CUDA, contiguous same-shape inputs, fp16/bf16/fp32,
1-D floating weight, last dimension <= 8192.  CPU, non-contiguous input,
torch.compile tracing and export keep the eager path.
"""

import os
from functools import lru_cache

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
    def _add_rmsnorm_fwd_kernel(
        X, U, W, RES, Y, INV,
        N_ROWS,
        EPS,
        D: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        base = row * D
        x = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
        if U is None:
            r = x
        else:
            u = tl.load(U + base + cols, mask=mask, other=0.0).to(tl.float32)
            r = x + u
            tl.store(RES + base + cols, r, mask=mask)
        r2 = tl.where(mask, r * r, 0.0)
        inv = tl.rsqrt(tl.sum(r2, axis=0) / D + EPS)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = r * inv * w
        tl.store(Y + base + cols, y, mask=mask)
        tl.store(INV + row, inv)

    @triton.jit
    def _add_rmsnorm_bwd_dx_kernel(
        GY, RES, W, INV, GX,
        D: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        base = row * D
        gy = tl.load(GY + base + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RES + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        inv = tl.load(INV + row).to(tl.float32)
        z = r * inv
        g = gy * w
        dot = tl.sum(tl.where(mask, g * z, 0.0), axis=0) / D
        dx = inv * (g - z * dot)
        tl.store(GX + base + cols, dx, mask=mask)

    @triton.jit
    def _add_rmsnorm_bwd_dw_kernel(
        GY, RES, INV, DW_PARTIAL,
        N_ROWS,
        D: tl.constexpr, BLOCK: tl.constexpr, ROWS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for i in tl.static_range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + i
            row_mask = row < N_ROWS
            load_mask = mask & row_mask
            base = row * D
            gy = tl.load(GY + base + cols, mask=load_mask, other=0.0).to(tl.float32)
            r = tl.load(RES + base + cols, mask=load_mask, other=0.0).to(tl.float32)
            inv = tl.load(INV + row, mask=row_mask, other=0.0).to(tl.float32)
            acc += gy * r * inv
        tl.store(DW_PARTIAL + pid * D + cols, acc, mask=mask)


_DISABLE_VALUES = ('1', 'true', 'yes')


def fused_add_rmsnorm_eligible(
    x: torch.Tensor, update: torch.Tensor, weight: torch.Tensor,
) -> bool:
    """Whether the fused Triton residual-add + RMSNorm kernel can run."""
    if os.environ.get('CODON_DISABLE_FUSED_ADD_RMSNORM', '').strip().lower() in _DISABLE_VALUES:
        return False
    if not _HAS_TRITON:
        return False
    if not (x.is_cuda and update.is_cuda and weight.is_cuda):
        return False
    if x.device != update.device or x.device != weight.device:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    # The residual stream is normally fp32 under autocast while the attention /
    # MLP update is bf16/fp16.  Keep the residual in x's dtype (fp32) and let
    # the kernel add in fp32; only disallow lowering a half-precision residual.
    if update.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if update.dtype != x.dtype and x.dtype != torch.float32:
        return False
    if not x.is_contiguous() or not update.is_contiguous():
        return False
    if x.shape != update.shape or x.ndim < 1 or x.numel() == 0:
        return False
    D = x.shape[-1]
    if D < 1 or D > 8192:
        return False
    if weight.ndim != 1 or weight.shape[0] != D or not weight.is_contiguous():
        return False
    if not weight.is_floating_point():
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


def _block_for(d: int) -> int:
    return max(16, triton.next_power_of_2(d))


@lru_cache(maxsize=1)
def _tuned_forward():
    # Optional tuning for repeated workloads. Older Triton versions cache only in memory.
    import inspect
    options = {"cache_results": True} if "cache_results" in inspect.signature(triton.autotune).parameters else {}
    return triton.autotune(
        configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4, 8)],
        key=["N_ROWS", "D"], **options,
    )(_add_rmsnorm_fwd_kernel)


class _FusedAddRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, update, weight, eps):
        rows = x.numel() // x.size(-1)
        D = x.size(-1)
        block = _block_for(D)
        residual = torch.empty_like(x) if update is not None else x
        out = torch.empty_like(x)
        inv = torch.empty(rows, dtype=torch.float32, device=x.device)
        tune = (update is None and os.getenv("CODON_TUNE_RMSNORM") == "1"
                and not torch.cuda.is_current_stream_capturing())
        kernel = _tuned_forward() if tune else _add_rmsnorm_fwd_kernel
        kernel[(rows,)](
            x, update, weight, residual, out, inv,
            rows,
            float(eps),
            D=D, BLOCK=block, **({} if tune else {"num_warps": 4}),
        )
        ctx.save_for_backward(residual, weight, inv)
        ctx.eps = float(eps)
        ctx.weight_requires_grad = weight.requires_grad
        ctx.update_dtype = update.dtype if update is not None else None
        if update is None:
            ctx.set_materialize_grads(False)
        return residual, out

    @staticmethod
    def backward(ctx, grad_residual, grad_out):
        residual, weight, inv = ctx.saved_tensors
        rows = residual.numel() // residual.size(-1)
        D = residual.size(-1)
        block = _block_for(D)
        gy = grad_out.contiguous() if not grad_out.is_contiguous() else grad_out
        grad_x = torch.empty_like(residual)
        _add_rmsnorm_bwd_dx_kernel[(rows,)](
            gy, residual, weight, inv, grad_x,
            D=D, BLOCK=block, num_warps=4,
        )
        if grad_residual is not None:
            grad_x = grad_x + grad_residual
        if ctx.weight_requires_grad:
            rows_per_prog = 32
            n_blocks = triton.cdiv(rows, rows_per_prog)
            partials = torch.empty(n_blocks, D, dtype=torch.float32, device=residual.device)
            _add_rmsnorm_bwd_dw_kernel[(n_blocks,)](
                gy, residual, inv, partials,
                rows,
                D=D, BLOCK=block, ROWS_PER_PROG=rows_per_prog, num_warps=4,
            )
            grad_weight = partials.sum(dim=0).to(weight.dtype)
        else:
            grad_weight = None
        if ctx.update_dtype is None:
            return grad_x, None, grad_weight, None
        grad_update = grad_x if grad_x.dtype == ctx.update_dtype else grad_x.to(ctx.update_dtype)
        return grad_x, grad_update, grad_weight, None


def triton_rmsnorm(x, weight, eps):
    """Reuse the fused kernel without allocating a residual or reading an update."""
    with torch.cuda.device(x.device):
        return _FusedAddRMSNormFunction.apply(x, None, weight, eps)[1]


def fused_add_rmsnorm(
    x: torch.Tensor, update: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6,
):
    """Return ``(residual, normalized)`` for the fused residual-add + RMSNorm.

    ``residual = x + update`` and ``normalized = rms_norm(residual, weight, eps)``.
    Both ``x`` and ``update`` receive the same gradient in the backward pass.
    """
    return _FusedAddRMSNormFunction.apply(x, update, weight, eps)
