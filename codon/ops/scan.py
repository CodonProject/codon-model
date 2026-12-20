"""Parallel prefix scan operators with Triton kernels.

Two first-order recurrences show up all over the chunk-wise linear-attention
operators (KDA / GDN) and in state-space models:

1. Element-wise affine recurrence (a diagonal state-space / gated linear scan)::

       s_t = a_t * s_{t-1} + b_t,        s_0 given (zero by default)

2. Matrix linear recurrence (the cross-chunk state recurrence of delta rule)::

       S_{i+1} = A_i @ S_i + B_i,        A_i in R^{Dk x Dk}, S_i in R^{Dk x Dv}

Both have the same associative composition ``(A_L, B_L) o (A_R, B_R) =
(A_L A_R, A_R B_L + B_R)`` (right transform applied after left).

The Triton implementations here run the whole sequence in one kernel launch:

* ``parallel_scan`` uses ``tl.associative_scan`` inside a loop over blocks of
  the sequence (a log-depth parallel scan per block), carrying the inclusive
  result of the previous block in registers.
* ``linear_recurrence_scan`` keeps the state tile ``[BLOCK_K, BLOCK_V]`` in
  registers and advances one chunk per loop iteration with an exact IEEE
  ``tl.dot`` (no TF32, which would break the fp32 accuracy of the chunk ops);
  applying the recurrence in order costs ``N`` matrix-vector products instead
  of the ``log2(N)`` rounds of full ``Dk x Dk x Dk`` prefix matmuls, while the
  single launch removes the per-round kernel launch overhead.

Both operators ship an analytic backward (a reverse scan for the state
gradient) with a torch fallback, so they run on CPU / non-Triton setups too.
While exporting (``codon.ops.meta.is_exporting()``: TorchScript tracing or ONNX
export) both operators skip the custom Triton / autograd paths and evaluate the
pure-torch implementation so the graph stays traceable.

See ``docs/ops/scan.md`` for the operator contracts and benchmarks.
"""
from typing import Optional, Tuple

import torch

from .meta import is_exporting, is_meta

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised only without triton
    triton = None
    tl = None
    HAS_TRITON = False

_TRITON_BACKEND = "triton"
_TORCH_BACKEND = "torch"

__all__ = [
    "HAS_TRITON",
    "parallel_scan",
    "parallel_scan_reference",
    "linear_recurrence_scan",
    "linear_recurrence_scan_reference",
]


def _prod(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _reduce_to_shape(grad: torch.Tensor, shape) -> torch.Tensor:
    """Sum ``grad`` over dimensions that were broadcast to reach it."""
    shape = tuple(shape)
    while grad.dim() > len(shape):
        grad = grad.sum(0)
    for dim, size in enumerate(shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim, keepdim=True)
    return grad


def _affine_block_config(L: int, D: int):
    """Pick ``(BLOCK_L, BLOCK_D)`` so the scan tile fits in shared memory.

    ``tl.associative_scan`` double-buffers its operands in shared memory; a
    ``64 x 256`` fp32 tile needs 128 KB and exceeds the 101 KB limit of the
    target GPU, so the tile area is capped at 8192 elements.
    """
    block_d = min(256, max(16, triton.next_power_of_2(D)))
    block_l = min(64, max(16, triton.next_power_of_2(L)))
    while block_l * block_d > 8192 and block_l > 16:
        block_l //= 2
    while block_l * block_d > 8192 and block_d > 16:
        block_d //= 2
    return block_l, block_d


# ============================================================
# Element-wise affine recurrence: s_t = a_t * s_{t-1} + b_t
# ============================================================
def parallel_scan_reference(
    a: torch.Tensor, b: torch.Tensor, s0: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Sequential reference for ``s_t = a_t * s_{t-1} + b_t``.

    Runs on any device and is differentiable, but is an O(L) python loop; it is
    the fallback when Triton / CUDA is unavailable and the oracle in tests.

    Args:
        a: ``(..., L, D)`` decay, or a broadcast form ``(..., L, 1)`` / ``(..., L)``.
        b: ``(..., L, D)`` inputs.
        s0: ``(..., D)`` initial state (broadcastable); ``None`` means zeros.

    Returns:
        Inclusive states ``(..., L, D)``.
    """
    a, b, s0 = _normalize_affine_inputs(a, b, s0)
    L = b.shape[-2]
    if L == 0:
        return b.new_empty(b.shape)
    state = torch.zeros_like(b[..., 0, :]) if s0 is None else s0
    out = []
    for t in range(L):
        state = a[..., t, :] * state + b[..., t, :]
        out.append(state)
    return torch.stack(out, dim=-2)


def _normalize_affine_inputs(a, b, s0):
    """Broadcast ``a`` to ``b``'s ``(..., L, D)`` or ``(..., L, 1)`` shape and
    ``s0`` to ``(..., D)``; returns views (differentiable under autograd)."""
    if a.shape == b.shape[:-1]:                 # (..., L) -> (..., L, 1)
        a = a.unsqueeze(-1)
    if a.shape != b.shape and a.shape != b.shape[:-1] + (1,):
        a = torch.broadcast_to(a, b.shape)
    batch_shape = b.shape[:-2]
    if batch_shape != a.shape[:-2]:
        a = a.expand(batch_shape + a.shape[-2:])
    if s0 is not None:
        s0 = torch.broadcast_to(s0, batch_shape + (b.shape[-1],))
    return a, b, s0


class _ParallelScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, s0):
        a3 = a.contiguous()
        b3 = b.contiguous()
        batch_shape = b3.shape[:-2]
        L, D = b3.shape[-2], b3.shape[-1]
        batch = _prod(batch_shape)
        a_broadcast = a3.shape[-1] == 1 and D != 1
        a3 = a3.reshape(batch, L, 1 if a_broadcast else D)
        b3 = b3.reshape(batch, L, D)
        s0_c = None if s0 is None else s0.contiguous().reshape(batch, D)
        out = torch.empty(batch, L, D, device=b.device, dtype=b.dtype)

        block_l, block_d = _affine_block_config(L, D)
        grid = (batch, triton.cdiv(D, block_d))
        _affine_scan_fwd_kernel[grid](
            a3, b3, s0_c, out,
            L, D,
            a3.stride(0), a3.stride(1), 0 if a_broadcast else a3.stride(2),
            b3.stride(0), b3.stride(1), b3.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            HAS_S0=s0_c is not None,
            A_BROADCAST=a_broadcast,
            BLOCK_L=block_l, BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(a3, b3, s0_c, out)
        ctx.batch_shape = batch_shape
        ctx.a_broadcast = a_broadcast
        ctx.a_shape = tuple(a.shape)
        ctx.b_shape = tuple(b.shape)
        ctx.s0_shape = None if s0 is None else tuple(s0.shape)
        ctx.input_dtype = a3.dtype
        return out.reshape(batch_shape + (L, D))

    @staticmethod
    def backward(ctx, dout):
        a3, b3, s0_c, out = ctx.saved_tensors
        a_broadcast = ctx.a_broadcast
        batch, L, D = b3.shape
        dout3 = dout.contiguous().reshape(batch, L, D).float()
        g3 = torch.empty(batch, L, D, device=dout.device, dtype=torch.float32)

        block_l, block_d = _affine_block_config(L, D)
        a3f = a3.float()
        grid = (batch, triton.cdiv(D, block_d))
        _affine_scan_bwd_kernel[grid](
            a3f, dout3, g3,
            L, D,
            a3f.stride(0), a3f.stride(1), 0 if a_broadcast else a3f.stride(2),
            dout3.stride(0), dout3.stride(1), dout3.stride(2),
            g3.stride(0), g3.stride(1), g3.stride(2),
            A_BROADCAST=a_broadcast,
            BLOCK_L=block_l, BLOCK_D=block_d,
            num_warps=4,
        )
        # G_t = dout_t + a_{t+1} G_{t+1}: grad_b = G, grad_a = G_t * s_{t-1}
        s_prev = torch.cat(
            [
                (s0_c if s0_c is not None else torch.zeros(batch, D, device=out.device, dtype=out.dtype))[:, None, :],
                out[:, :-1, :],
            ],
            dim=1,
        ).float()
        da_full = g3 * s_prev
        if a_broadcast:
            da = da_full.sum(-1, keepdim=True)
        else:
            da = da_full
        da = da.reshape(ctx.a_shape).to(ctx.input_dtype)
        db = g3.reshape(ctx.b_shape).to(ctx.input_dtype)
        if s0_c is None:
            ds0 = None
        else:
            ds0_full = g3[:, 0, :] * a3f[:, 0, :]       # (batch, D)
            ds0 = _reduce_to_shape(
                ds0_full.reshape(ctx.batch_shape + (D,)), ctx.s0_shape
            ).to(ctx.input_dtype)
        return da, db, ds0


def parallel_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
    backend: str = "auto",
) -> torch.Tensor:
    """Inclusive parallel scan of the affine recurrence ``s_t = a_t * s_{t-1} + b_t``.

    Args:
        a: ``(..., L, D)`` decay, or a broadcast form ``(..., L, 1)`` / ``(..., L)``
            sharing one decay across the ``D`` channels.
        b: ``(..., L, D)`` inputs.
        s0: ``(..., D)`` initial state (broadcastable); ``None`` means zeros.
        backend: ``"auto"`` (Triton on CUDA, torch fallback elsewhere),
            ``"triton"`` or ``"torch"``.

    Returns:
        ``(..., L, D)`` inclusive states ``s_t``, differentiable with respect to
        ``a``, ``b`` and ``s0``.
    """
    if a.is_cuda != b.is_cuda:
        raise ValueError("a and b must be on the same device")
    if s0 is not None and s0.is_cuda != b.is_cuda:
        raise ValueError("s0 must be on the same device as b")
    dtype = torch.promote_types(a.dtype, b.dtype)
    if s0 is not None:
        dtype = torch.promote_types(dtype, s0.dtype)
    a, b = a.to(dtype), b.to(dtype)
    s0 = None if s0 is None else s0.to(dtype)
    a, b, s0 = _normalize_affine_inputs(a, b, s0)
    L, D = b.shape[-2], b.shape[-1]
    if L == 0 or D == 0 or _prod(b.shape[:-2]) == 0:
        return b.new_empty(b.shape)
    exporting = is_exporting() or is_meta(a) or is_meta(b) or is_meta(s0)
    use_triton = (
        not exporting
        and backend != _TORCH_BACKEND
        and HAS_TRITON
        and a.is_cuda
        and b.is_cuda
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if backend == _TRITON_BACKEND and not exporting and not use_triton:
        raise RuntimeError(
            "triton parallel_scan requires CUDA float16/bfloat16/float32 tensors and a Triton installation"
        )
    if not use_triton:
        return parallel_scan_reference(a, b, s0)
    return _ParallelScan.apply(a, b, s0)


if HAS_TRITON:

    @triton.jit
    def _affine_combine(a_l, b_l, a_r, b_r):
        # (A_R, B_R) applied after (A_L, B_L): x -> A_R (A_L x + B_L) + B_R
        return a_l * a_r, b_l * a_r + b_r

    @triton.jit
    def _affine_scan_fwd_kernel(
        a_ptr, b_ptr, s0_ptr, out_ptr,
        L, D,
        stride_a_b, stride_a_l, stride_a_d,
        stride_b_b, stride_b_l, stride_b_d,
        stride_o_b, stride_o_l, stride_o_d,
        HAS_S0: tl.constexpr,
        A_BROADCAST: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        if HAS_S0:
            h = tl.load(s0_ptr + pid_b * D + offs_d, mask=mask_d,
                        other=0.0).to(tl.float32)
        else:
            h = tl.zeros([BLOCK_D], dtype=tl.float32)

        a_base = a_ptr + pid_b * stride_a_b
        b_base = b_ptr + pid_b * stride_b_b
        o_base = out_ptr + pid_b * stride_o_b

        for start in range(0, L, BLOCK_L):
            offs_l = start + tl.arange(0, BLOCK_L)
            mask_l = offs_l < L
            mask = mask_l[:, None] & mask_d[None, :]
            if A_BROADCAST:
                a = tl.load(a_base + offs_l * stride_a_l, mask=mask_l,
                            other=1.0).to(tl.float32)
                a = a[:, None] + tl.zeros([BLOCK_L, BLOCK_D], dtype=tl.float32)
            else:
                a = tl.load(
                    a_base + offs_l[:, None] * stride_a_l + offs_d[None, :] * stride_a_d,
                    mask=mask, other=1.0,
                ).to(tl.float32)
            b = tl.load(
                b_base + offs_l[:, None] * stride_b_l + offs_d[None, :] * stride_b_d,
                mask=mask, other=0.0,
            ).to(tl.float32)
            A, B = tl.associative_scan((a, b), axis=0, combine_fn=_affine_combine)
            out = A * h[None, :] + B
            tl.store(
                o_base + offs_l[:, None] * stride_o_l + offs_d[None, :] * stride_o_d,
                out.to(out_ptr.dtype.element_ty), mask=mask,
            )
            local = tl.arange(0, BLOCK_L)
            last = tl.minimum(BLOCK_L, L - start) - 1
            h = tl.sum(tl.where(local[:, None] == last, out, 0.0), axis=0)

    @triton.jit
    def _affine_scan_bwd_kernel(
        a_ptr, dout_ptr, g_ptr,
        L, D,
        stride_a_b, stride_a_l, stride_a_d,
        stride_d_b, stride_d_l, stride_d_d,
        stride_g_b, stride_g_l, stride_g_d,
        A_BROADCAST: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Reverse scan: G_t = dout_t + a_{t+1} * G_{t+1}, with G_L = 0.
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        g = tl.zeros([BLOCK_D], dtype=tl.float32)

        a_base = a_ptr + pid_b * stride_a_b
        d_base = dout_ptr + pid_b * stride_d_b
        g_base = g_ptr + pid_b * stride_g_b

        num_blocks = tl.cdiv(L, BLOCK_L)
        for blk in range(num_blocks):
            start = (num_blocks - 1 - blk) * BLOCK_L
            offs_l = start + tl.arange(0, BLOCK_L)
            mask_l = offs_l < L
            mask = mask_l[:, None] & mask_d[None, :]
            if A_BROADCAST:
                a_next = tl.load(a_base + (offs_l + 1) * stride_a_l,
                                 mask=offs_l + 1 < L, other=1.0).to(tl.float32)
                a_next = a_next[:, None] + tl.zeros([BLOCK_L, BLOCK_D], dtype=tl.float32)
            else:
                a_next = tl.load(
                    a_base + (offs_l[:, None] + 1) * stride_a_l + offs_d[None, :] * stride_a_d,
                    mask=(offs_l[:, None] + 1 < L) & mask_d[None, :], other=1.0,
                ).to(tl.float32)
            dout = tl.load(
                d_base + offs_l[:, None] * stride_d_l + offs_d[None, :] * stride_d_d,
                mask=mask, other=0.0,
            ).to(tl.float32)
            U, G = tl.associative_scan((a_next, dout), axis=0,
                                       combine_fn=_affine_combine, reverse=True)
            out = G + U * g[None, :]
            tl.store(
                g_base + offs_l[:, None] * stride_g_l + offs_d[None, :] * stride_g_d,
                out, mask=mask,
            )
            local = tl.arange(0, BLOCK_L)
            g = tl.sum(tl.where(local[:, None] == 0, out, 0.0), axis=0)


# ============================================================
# Matrix linear recurrence: S_{i+1} = A_i @ S_i + B_i
# ============================================================
def linear_recurrence_scan_reference(
    A: torch.Tensor, B: torch.Tensor, S0: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequential O(N) reference for ``S_{i+1} = A_i @ S_i + B_i``.

    Returns:
        ``P``: ``(..., N, Dk, Dv)`` entry states ``P[..., i] = S_i``;
        ``S_final``: ``(..., Dk, Dv)`` state after the last step.
    """
    N = A.shape[-3]
    Dk, Dv = A.shape[-2], B.shape[-1]
    if S0 is None:
        S = A.new_zeros(A.shape[:-3] + (Dk, Dv))
    else:
        S = S0.to(torch.promote_types(A.dtype, S0.dtype))
    P = []
    for i in range(N):
        P.append(S)
        S = A[..., i, :, :] @ S + B[..., i, :, :]
    Pf = torch.stack(P, dim=-3) if N > 0 else A.new_empty(A.shape[:-3] + (0, Dk, Dv))
    return Pf, S


def _torch_linear_recurrence_scan(
    A: torch.Tensor, B: torch.Tensor, S0: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable torch fallback: Hillis-Steele doubling on the affine pairs."""
    N = A.shape[-3]
    if N == 0:
        Dk, Dv = A.shape[-2], B.shape[-1]
        S = A.new_zeros(A.shape[:-3] + (Dk, Dv)) if S0 is None else S0
        return S.new_empty(A.shape[:-3] + (0, Dk, Dv)), S
    Dk, Dv = A.shape[-2], B.shape[-1]
    compute_dtype = torch.float64 if A.dtype == torch.float64 else torch.float32
    A32, B32 = A.to(compute_dtype), B.to(compute_dtype)
    S032 = A32.new_zeros(A32.shape[:-3] + (Dk, Dv)) if S0 is None else S0.to(compute_dtype)
    Aa, Bb = A32, B32
    step = 1
    while step < N:
        A_tail, B_tail = Aa[..., step:, :, :], Bb[..., step:, :, :]
        A_head, B_head = Aa[..., :-step, :, :], Bb[..., :-step, :, :]
        new_A = A_tail @ A_head
        new_B = A_tail @ B_head + B_tail
        Aa = torch.cat([Aa[..., :step, :, :], new_A], dim=-3)
        Bb = torch.cat([Bb[..., :step, :, :], new_B], dim=-3)
        step *= 2
    states = Aa @ S032.unsqueeze(-3) + Bb
    P = torch.cat([S032.unsqueeze(-3), states[..., :-1, :, :]], dim=-3)
    out_dtype = torch.promote_types(A.dtype, B.dtype)
    if S0 is not None:
        out_dtype = torch.promote_types(out_dtype, S0.dtype)
    return P.to(out_dtype), states[..., -1, :, :].to(out_dtype)


class _LinearRecurrenceScan(torch.autograd.Function):
    @staticmethod
    def _config(Dk: int, Dv: int, backward: bool):
        """Launch tile / warp / stage heuristic (tuned on an RTX 5070 Laptop).

        ``BLOCK_K`` must cover the full ``Dk`` because all output rows of the
        state tile depend on all input rows of the previous one.  ``BLOCK_V``
        is kept small for ``Dk=128``: with a ``128 x 64`` tile the register and
        shared-memory footprint spills and the kernel is slower than torch's
        batched matmul, while ``128 x 16`` with 16 warps stays in registers.
        """
        block_k = max(16, triton.next_power_of_2(Dk))
        if block_k <= 32:
            block_v, warps, stages = 32, 4, (2 if backward else 1)
        elif block_k <= 64:
            block_v, warps, stages = (16, 8, 3) if backward else (32, 8, 2)
        else:
            block_v, warps, stages = 16, 16, (1 if backward else 2)
        block_v = min(block_v, max(16, triton.next_power_of_2(Dv)))
        return block_k, block_v, warps, stages

    @staticmethod
    def forward(ctx, A, B, S0, has_s0):
        batch_shape = A.shape[:-3]
        N, Dk, Dv = A.shape[-3], A.shape[-2], B.shape[-1]
        batch = _prod(batch_shape)
        A32 = A.float().reshape(batch, N, Dk, Dk).contiguous()
        B32 = B.float().reshape(batch, N, Dk, Dv).contiguous()
        S032 = S0.float().reshape(batch, Dk, Dv).contiguous()
        P32 = torch.empty(batch, N, Dk, Dv, device=A.device, dtype=torch.float32)
        Sf32 = torch.empty(batch, Dk, Dv, device=A.device, dtype=torch.float32)
        block_k, block_v, warps, stages = _LinearRecurrenceScan._config(Dk, Dv, backward=False)
        grid = (batch, triton.cdiv(Dv, block_v))
        _linear_scan_fwd_kernel[grid](
            A32, B32, S032, P32, Sf32,
            N, Dk, Dv,
            A32.stride(0), A32.stride(1), A32.stride(2), A32.stride(3),
            B32.stride(0), B32.stride(1), B32.stride(2), B32.stride(3),
            P32.stride(0), P32.stride(1), P32.stride(2), P32.stride(3),
            S032.stride(0), S032.stride(1), S032.stride(2),
            Sf32.stride(0), Sf32.stride(1), Sf32.stride(2),
            HAS_S0=has_s0,
            BLOCK_K=block_k, BLOCK_V=block_v,
            num_warps=warps,
            num_stages=stages,
        )
        ctx.save_for_backward(A32, P32)
        ctx.batch_shape = batch_shape
        ctx.has_s0 = has_s0
        ctx.A_shape = tuple(A.shape)
        ctx.B_shape = tuple(B.shape)
        ctx.S0_shape = tuple(S0.shape)
        out_dtype = torch.promote_types(A.dtype, B.dtype)
        ctx.input_dtype = A.dtype
        return P32.reshape(batch_shape + (N, Dk, Dv)).to(out_dtype), Sf32.reshape(batch_shape + (Dk, Dv)).to(out_dtype)

    @staticmethod
    def backward(ctx, dP, dS):
        A32, P32 = ctx.saved_tensors
        batch, N, Dk, Dv = P32.shape
        dP32 = torch.zeros_like(P32) if dP is None else dP.float().reshape(batch, N, Dk, Dv).contiguous()
        dS32 = (
            torch.zeros(batch, Dk, Dv, device=P32.device, dtype=torch.float32)
            if dS is None
            else dS.float().reshape(batch, Dk, Dv).contiguous()
        )
        G_next = torch.empty(batch, N, Dk, Dv, device=P32.device, dtype=torch.float32)
        G0 = torch.empty(batch, Dk, Dv, device=P32.device, dtype=torch.float32)
        block_k, block_v, warps, stages = _LinearRecurrenceScan._config(Dk, Dv, backward=True)
        grid = (batch, triton.cdiv(Dv, block_v))
        _linear_scan_bwd_kernel[grid](
            A32, dP32, dS32, G_next, G0,
            N, Dk, Dv,
            A32.stride(0), A32.stride(1), A32.stride(2), A32.stride(3),
            dP32.stride(0), dP32.stride(1), dP32.stride(2), dP32.stride(3),
            G_next.stride(0), G_next.stride(1), G_next.stride(2), G_next.stride(3),
            dS32.stride(0), dS32.stride(1), dS32.stride(2),
            G0.stride(0), G0.stride(1), G0.stride(2),
            BLOCK_K=block_k, BLOCK_V=block_v,
            num_warps=warps,
            num_stages=stages,
        )
        dA32 = G_next @ P32.transpose(-1, -2)          # (batch, N, Dk, Dk)
        dB32 = G_next
        dA = dA32.reshape(ctx.A_shape).to(ctx.input_dtype)
        dB = dB32.reshape(ctx.B_shape).to(ctx.input_dtype)
        dS0 = G0.reshape(ctx.S0_shape).to(ctx.input_dtype) if ctx.has_s0 else None
        return dA, dB, dS0, None


def linear_recurrence_scan(
    A: torch.Tensor,
    B: torch.Tensor,
    S0: Optional[torch.Tensor] = None,
    backend: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inclusive parallel scan of ``S_{i+1} = A_i @ S_i + B_i`` with Triton kernels.

    Shared operator of the KDA / GDN chunk implementations: the forward and
    backward run in a single Triton launch each on CUDA, and in ``log2(N)``
    rounds of batched matmul on the torch fallback path.

    Args:
        A: ``(..., N, Dk, Dk)`` state transitions.
        B: ``(..., N, Dk, Dv)`` inputs.
        S0: ``(..., Dk, Dv)`` initial state; ``None`` means zeros.
        backend: ``"auto"``, ``"triton"`` or ``"torch"``.

    Returns:
        ``P``: ``(..., N, Dk, Dv)`` entry states ``P[..., i] = S_i``;
        ``S_final``: ``(..., Dk, Dv)`` state after the last chunk.
    """
    if A.shape[-3] != B.shape[-3] or A.shape[-2] != B.shape[-2] or A.shape[-1] != B.shape[-2]:
        raise ValueError(f"incompatible shapes: A={tuple(A.shape)} B={tuple(B.shape)}")
    if A.shape[:-3] != B.shape[:-3]:
        raise ValueError("A and B must share their leading batch dimensions")
    if S0 is not None and tuple(S0.shape) != tuple(A.shape[:-3] + (A.shape[-2], B.shape[-1])):
        try:
            S0 = torch.broadcast_to(S0, A.shape[:-3] + (A.shape[-2], B.shape[-1]))
        except RuntimeError as exc:
            raise ValueError(
                f"S0 shape {tuple(S0.shape)} is not broadcastable to {tuple(A.shape[:-3] + (A.shape[-2], B.shape[-1]))}"
            ) from exc
    dtype = torch.promote_types(A.dtype, B.dtype)
    if S0 is not None:
        dtype = torch.promote_types(dtype, S0.dtype)
    A, B = A.to(dtype), B.to(dtype)
    S0 = None if S0 is None else S0.to(dtype)
    batch_shape = A.shape[:-3]
    N, Dk, Dv = A.shape[-3], A.shape[-2], B.shape[-1]
    batch = _prod(batch_shape)
    if N == 0 or Dk == 0 or Dv == 0 or batch == 0:
        if N == 0 or Dk == 0 or Dv == 0:
            S = B.new_zeros(batch_shape + (Dk, Dv)) if S0 is None else S0
            P = B.new_empty(batch_shape + (N, Dk, Dv))
            return P, S
        return B.new_empty(batch_shape + (N, Dk, Dv)), (B.new_zeros(batch_shape + (Dk, Dv)) if S0 is None else S0)
    exporting = is_exporting() or is_meta(A) or is_meta(B) or is_meta(S0)
    use_triton = (
        not exporting
        and backend != _TORCH_BACKEND
        and HAS_TRITON
        and A.is_cuda
        and B.is_cuda
        and (S0 is None or S0.is_cuda)
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if backend == _TRITON_BACKEND and not exporting and not use_triton:
        raise RuntimeError(
            "triton linear_recurrence_scan requires CUDA float16/bfloat16/float32 tensors and a Triton installation"
        )
    if not use_triton:
        return _torch_linear_recurrence_scan(A, B, S0)
    has_s0 = S0 is not None
    if not has_s0:
        S0 = torch.zeros(batch_shape + (Dk, Dv), device=A.device, dtype=dtype)
    return _LinearRecurrenceScan.apply(A, B, S0, has_s0)


if HAS_TRITON:

    @triton.jit
    def _linear_scan_fwd_kernel(
        a_ptr, b_ptr, s0_ptr, p_ptr, sf_ptr,
        N, DK, DV,
        stride_ab, stride_an, stride_ak, stride_ak2,
        stride_bb, stride_bn, stride_bk, stride_bv,
        stride_pb, stride_pn, stride_pk, stride_pv,
        stride_sb, stride_sk, stride_sv,
        stride_fb, stride_fk, stride_fv,
        HAS_S0: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = offs_k < DK
        mask_v = offs_v < DV
        mask = mask_k[:, None] & mask_v[None, :]
        if HAS_S0:
            s = tl.load(
                s0_ptr + pid_b * stride_sb + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                mask=mask, other=0.0,
            ).to(tl.float32)
        else:
            s = tl.zeros([BLOCK_K, BLOCK_V], dtype=tl.float32)
        a_base = a_ptr + pid_b * stride_ab
        b_base = b_ptr + pid_b * stride_bb
        p_base = p_ptr + pid_b * stride_pb
        mask_a = mask_k[:, None] & mask_k[None, :]
        for i in range(N):
            tl.store(
                p_base + i * stride_pn + offs_k[:, None] * stride_pk + offs_v[None, :] * stride_pv,
                s, mask=mask,
            )
            a = tl.load(
                a_base + i * stride_an + offs_k[:, None] * stride_ak + offs_k[None, :] * stride_ak2,
                mask=mask_a, other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_base + i * stride_bn + offs_k[:, None] * stride_bk + offs_v[None, :] * stride_bv,
                mask=mask, other=0.0,
            ).to(tl.float32)
            s = tl.dot(a, s, input_precision="ieee") + b
        tl.store(
            sf_ptr + pid_b * stride_fb + offs_k[:, None] * stride_fk + offs_v[None, :] * stride_fv,
            s, mask=mask,
        )

    @triton.jit
    def _linear_scan_bwd_kernel(
        a_ptr, dp_ptr, ds_ptr, g_ptr, g0_ptr,
        N, DK, DV,
        stride_ab, stride_an, stride_ak, stride_ak2,
        stride_dpb, stride_dpn, stride_dpk, stride_dpv,
        stride_gb, stride_gn, stride_gk, stride_gv,
        stride_dsb, stride_dsk, stride_dsv,
        stride_g0b, stride_g0k, stride_g0v,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = offs_k < DK
        mask_v = offs_v < DV
        mask = mask_k[:, None] & mask_v[None, :]
        mask_a = mask_k[:, None] & mask_k[None, :]
        g = tl.load(
            ds_ptr + pid_b * stride_dsb + offs_k[:, None] * stride_dsk + offs_v[None, :] * stride_dsv,
            mask=mask, other=0.0,
        ).to(tl.float32)
        a_base = a_ptr + pid_b * stride_ab
        dp_base = dp_ptr + pid_b * stride_dpb
        g_base = g_ptr + pid_b * stride_gb
        for blk in range(N):
            i = N - 1 - blk
            tl.store(
                g_base + i * stride_gn + offs_k[:, None] * stride_gk + offs_v[None, :] * stride_gv,
                g, mask=mask,
            )
            a = tl.load(
                a_base + i * stride_an + offs_k[:, None] * stride_ak + offs_k[None, :] * stride_ak2,
                mask=mask_a, other=0.0,
            ).to(tl.float32)
            dp = tl.load(
                dp_base + i * stride_dpn + offs_k[:, None] * stride_dpk + offs_v[None, :] * stride_dpv,
                mask=mask, other=0.0,
            ).to(tl.float32)
            g = tl.dot(tl.trans(a), g, input_precision="ieee") + dp
        tl.store(
            g0_ptr + pid_b * stride_g0b + offs_k[:, None] * stride_g0k + offs_v[None, :] * stride_g0v,
            g, mask=mask,
        )
