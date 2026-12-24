"""Fused QK-RMSNorm + RoPE forward/backward kernels (Triton).

For full-head RoPE (``rope_dim == 0``) the attention path does::

    q = q_norm(q)                    # per-head RMSNorm, fp32-promoted under autocast
    q = q.to(compute_dtype)          # cast back
    q = position_emb(q, ...)         # RoPE: cos/sin rotation of halves

The fused kernel reads q once, computes the fp32 RMSNorm and immediately
applies the RoPE rotation, writing only the rotated result.  This removes the
autocast fp32 round-trip, the fp32->bf16 cast and the separate RoPE pass.  The
backward recomputes both derivatives in a single kernel and reduces the norm
weight gradient per block of rows.

Only used when eligible: CUDA, fp16/bf16/fp32, 4-D ``[B, H, T, D]`` q/k with
last stride 1, even D, a 1-D RMSNorm weight, and cos/sin with shape
``([1|B], 1, T, D)``.  CPU, partial RoPE, non-Rotary position modules,
torch.compile tracing and export keep the eager path.
"""

import os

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
    def _qk_norm_rope_fwd_kernel(
        X, W, COS, SIN, OUT, INV,
        T, H,
        sx_b, sx_h, sx_t,
        sc_b, sc_t,
        EPS,
        D: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < HALF
        t = row % T
        bh = row // T
        h = bh % H
        b = bh // H
        xbase = b * sx_b + h * sx_h + t * sx_t
        cbase = b * sc_b + t * sc_t
        x1 = tl.load(X + xbase + d, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X + xbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        ss = tl.sum(tl.where(mask, x1 * x1 + x2 * x2, 0.0), axis=0)
        inv = tl.rsqrt(ss / D + EPS)
        w1 = tl.load(W + d, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W + d + HALF, mask=mask, other=0.0).to(tl.float32)
        n1 = x1 * inv * w1
        n2 = x2 * inv * w2
        c1 = tl.load(COS + cbase + d, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(COS + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(SIN + cbase + d, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(SIN + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        o1 = n1 * c1 - n2 * s1
        o2 = n2 * c2 + n1 * s2
        obase = row * D
        tl.store(OUT + obase + d, o1, mask=mask)
        tl.store(OUT + obase + d + HALF, o2, mask=mask)
        tl.store(INV + row, inv)

    @triton.jit
    def _qk_norm_rope_bwd_dx_kernel(
        G, X, W, COS, SIN, INV, GX,
        T, H,
        gx_b, gx_h, gx_t,
        sx_b, sx_h, sx_t,
        sc_b, sc_t,
        D: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < HALF
        t = row % T
        bh = row // T
        h = bh % H
        b = bh // H
        gbase = row * D
        xbase = b * sx_b + h * sx_h + t * sx_t
        cbase = b * sc_b + t * sc_t
        gy1 = tl.load(G + gbase + d, mask=mask, other=0.0).to(tl.float32)
        gy2 = tl.load(G + gbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X + xbase + d, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X + xbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(W + d, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W + d + HALF, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(COS + cbase + d, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(COS + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(SIN + cbase + d, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(SIN + cbase + d + HALF, mask=mask, other=0.0).to(tl.float32)
        inv = tl.load(INV + row).to(tl.float32)
        z1 = x1 * inv
        z2 = x2 * inv
        # R^T applied to grad_out
        gn1 = gy1 * c1 + gy2 * s2
        gn2 = -gy1 * s1 + gy2 * c2
        gz1 = gn1 * w1
        gz2 = gn2 * w2
        dot = tl.sum(tl.where(mask, gz1 * z1 + gz2 * z2, 0.0), axis=0) / D
        dx1 = inv * (gz1 - z1 * dot)
        dx2 = inv * (gz2 - z2 * dot)
        tl.store(GX + gbase + d, dx1, mask=mask)
        tl.store(GX + gbase + d + HALF, dx2, mask=mask)

    @triton.jit
    def _qk_norm_rope_bwd_dw_kernel(
        G, X, W, COS, SIN, INV, DW_PARTIAL,
        N_ROWS, T, H,
        sx_b, sx_h, sx_t,
        sc_b, sc_t,
        D: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < HALF
        acc1 = tl.zeros([BLOCK], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK], dtype=tl.float32)
        for i in tl.static_range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + i
            row_mask = row < N_ROWS
            load_mask = mask & row_mask
            t = row % T
            bh = row // T
            h = bh % H
            b = bh // H
            gbase = row * D
            xbase = b * sx_b + h * sx_h + t * sx_t
            cbase = b * sc_b + t * sc_t
            gy1 = tl.load(G + gbase + d, mask=load_mask, other=0.0).to(tl.float32)
            gy2 = tl.load(G + gbase + d + HALF, mask=load_mask, other=0.0).to(tl.float32)
            x1 = tl.load(X + xbase + d, mask=load_mask, other=0.0).to(tl.float32)
            x2 = tl.load(X + xbase + d + HALF, mask=load_mask, other=0.0).to(tl.float32)
            w1 = tl.load(W + d, mask=load_mask, other=0.0).to(tl.float32)
            w2 = tl.load(W + d + HALF, mask=load_mask, other=0.0).to(tl.float32)
            c1 = tl.load(COS + cbase + d, mask=load_mask, other=0.0).to(tl.float32)
            c2 = tl.load(COS + cbase + d + HALF, mask=load_mask, other=0.0).to(tl.float32)
            s1 = tl.load(SIN + cbase + d, mask=load_mask, other=0.0).to(tl.float32)
            s2 = tl.load(SIN + cbase + d + HALF, mask=load_mask, other=0.0).to(tl.float32)
            inv = tl.load(INV + row, mask=row_mask, other=0.0).to(tl.float32)
            z1 = x1 * inv
            z2 = x2 * inv
            gn1 = gy1 * c1 + gy2 * s2
            gn2 = -gy1 * s1 + gy2 * c2
            acc1 += gn1 * z1
            acc2 += gn2 * z2
        pbase = pid * D
        tl.store(DW_PARTIAL + pbase + d, acc1, mask=mask)
        tl.store(DW_PARTIAL + pbase + d + HALF, acc2, mask=mask)


_DISABLE_VALUES = ('1', 'true', 'yes')


def fused_qk_norm_rope_eligible(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
) -> bool:
    """Whether the fused Triton QK-Norm + RoPE kernel can process the inputs."""
    if os.environ.get('CODON_DISABLE_FUSED_QK_NORM_ROPE', '').strip().lower() in _DISABLE_VALUES:
        return False
    if not _HAS_TRITON:
        return False
    if not (x.is_cuda and weight.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if x.device != weight.device or x.device != cos.device or x.device != sin.device:
        return False
    if x.ndim != 4:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if cos.dtype != x.dtype or sin.dtype != x.dtype:
        return False
    B, H, T, D = x.shape
    if B < 1 or H < 1 or T < 1:
        return False
    if D < 2 or D % 2 != 0 or x.stride(-1) != 1:
        return False
    if weight.ndim != 1 or weight.shape[0] != D or not weight.is_contiguous():
        return False
    if not weight.is_floating_point():
        return False
    if cos.shape != sin.shape or cos.ndim != 4:
        return False
    if cos.shape[0] not in (1, B) or cos.shape[1] != 1 or cos.shape[2] != T or cos.shape[3] != D:
        return False
    if not cos.is_contiguous() or not sin.is_contiguous():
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


def _block_for(half: int) -> int:
    return min(max(16, triton.next_power_of_2(half)), 256)


def _cos_strides(cos: torch.Tensor, B: int):
    sc_b = 0 if cos.shape[0] == 1 else cos.stride(0)
    return sc_b, cos.stride(2)


class _FusedQKNormRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, cos, sin):
        B, H, T, D = x.shape
        out = torch.empty((B, H, T, D), dtype=x.dtype, device=x.device)
        inv = torch.empty(B * H * T, dtype=torch.float32, device=x.device)
        half = D // 2
        block = _block_for(half)
        sc_b, sc_t = _cos_strides(cos, B)
        _qk_norm_rope_fwd_kernel[(B * H * T,)](
            x, weight, cos, sin, out, inv,
            T, H,
            x.stride(0), x.stride(1), x.stride(2),
            sc_b, sc_t,
            float(eps),
            D=D, HALF=half, BLOCK=block, num_warps=4,
        )
        ctx.save_for_backward(x, weight, cos, sin, inv)
        ctx.weight_requires_grad = weight.requires_grad
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, cos, sin, inv = ctx.saved_tensors
        B, H, T, D = x.shape
        g = grad_out.contiguous() if not grad_out.is_contiguous() else grad_out
        grad_x = torch.empty((B, H, T, D), dtype=x.dtype, device=x.device)
        half = D // 2
        block = _block_for(half)
        sc_b, sc_t = _cos_strides(cos, B)
        _qk_norm_rope_bwd_dx_kernel[(B * H * T,)](
            g, x, weight, cos, sin, inv, grad_x,
            T, H,
            grad_x.stride(0), grad_x.stride(1), grad_x.stride(2),
            x.stride(0), x.stride(1), x.stride(2),
            sc_b, sc_t,
            D=D, HALF=half, BLOCK=block, num_warps=4,
        )
        grad_weight = None
        if ctx.weight_requires_grad:
            rows = B * H * T
            rows_per_prog = 32
            n_blocks = triton.cdiv(rows, rows_per_prog)
            partials = torch.empty(n_blocks, D, dtype=torch.float32, device=x.device)
            _qk_norm_rope_bwd_dw_kernel[(n_blocks,)](
                g, x, weight, cos, sin, inv, partials,
                rows, T, H,
                x.stride(0), x.stride(1), x.stride(2),
                sc_b, sc_t,
                D=D, HALF=half, BLOCK=block, ROWS_PER_PROG=rows_per_prog, num_warps=4,
            )
            grad_weight = partials.sum(dim=0).to(weight.dtype)
        return grad_x, grad_weight, None, None, None


def fused_qk_norm_rope(
    x: torch.Tensor, weight: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor,
) -> torch.Tensor:
    """Apply per-head RMSNorm followed by full-head RoPE (fused Triton kernel).

    The caller checks :func:`fused_qk_norm_rope_eligible`.  ``x`` has shape
    ``[B, H, T, D]``; ``cos``/``sin`` have shape ``[1|B, 1, T, D]``.
    """
    return _FusedQKNormRopeFunction.apply(x, weight, eps, cos, sin)
