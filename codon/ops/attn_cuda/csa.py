import torch
import math

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

from ._dispatch import (
    TRITON_ATTN_DTYPES,
    check_forward_only,
    check_no_tracing,
    triton_dim_ok,
)


if HAS_TRITON:
    @triton.jit
    def _csa_forward_kernel(
        Q, Selected_KV, W_k, W_v, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_skz, stride_skn, stride_skd,
        stride_wk_d, stride_wk_h,
        stride_wv_d, stride_wv_h,
        stride_oz, stride_oh, stride_om, stride_ok,
        B, H, L_q, TopK,
        Compressed_Dim: tl.constexpr, Head_Dim: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        SM_SCALE: tl.constexpr, IS_FP32: tl.constexpr
    ):
        start_m = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H
        off_h = off_hz % H

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, Head_Dim)
        offs_cd = tl.arange(0, Compressed_Dim)

        q_ptrs = Q + off_z * stride_qz + off_h * stride_qh + (offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk)
        q = tl.load(q_ptrs, mask=offs_m[:, None] < L_q, other=0.0)

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, Head_Dim], dtype=tl.float32)

        wk_ptrs = W_k + offs_cd[:, None] * stride_wk_d + off_h * Head_Dim + offs_d[None, :]
        wv_ptrs = W_v + offs_cd[:, None] * stride_wv_d + off_h * Head_Dim + offs_d[None, :]
        w_k = tl.load(wk_ptrs)
        w_v = tl.load(wv_ptrs)
        if IS_FP32:
            w_k = w_k.to(tl.float32)
            w_v = w_v.to(tl.float32)

        for start_n in range(0, TopK, BLOCK_N):
            cols = start_n + offs_n
            skv_ptrs = Selected_KV + off_z * stride_skz + cols[:, None] * stride_skn + offs_cd[None, :] * stride_skd
            skv = tl.load(skv_ptrs, mask=cols[:, None] < TopK, other=0.0)

            if IS_FP32:
                k = tl.dot(skv, w_k, input_precision="ieee")
                v = tl.dot(skv, w_v, input_precision="ieee")
                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * SM_SCALE
            else:
                k = tl.dot(skv, w_k).to(q.dtype)
                v = tl.dot(skv, w_v).to(q.dtype)
                qk = tl.dot(q, tl.trans(k)) * SM_SCALE
            qk = tl.where(offs_m[:, None] < L_q, qk, float("-inf"))
            qk = tl.where(cols[None, :] < TopK, qk, float("-inf"))

            m_ij = tl.max(qk, 1)
            m_next = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_next)
            p = tl.exp(qk - m_next[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_next

            if IS_FP32:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

        acc = acc / l_i[:, None]
        o_ptrs = Out + off_z * stride_oz + off_h * stride_oh + (offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok)
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < L_q)


def triton_csa_forward(q: torch.Tensor, selected_kv: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor, sm_scale: float = None) -> torch.Tensor:
    if not HAS_TRITON or not q.is_cuda:
        raise NotImplementedError("Triton CSA is not available or input is not CUDA tensor.")
    if q.dtype not in TRITON_ATTN_DTYPES:
        raise TypeError(f"triton_csa_forward supports float16/bfloat16/float32, got {q.dtype}")
    if q.dim() != 4 or selected_kv.dim() != 3 or w_k.dim() != 2 or w_v.dim() != 2:
        raise ValueError("triton_csa_forward expects q [B,H,L,D], selected_kv [B,K,Compressed], w_k/w_v [Compressed,H*D]")

    B, H, L_q, Head_Dim = q.shape
    B_kv, TopK, Compressed_Dim = selected_kv.shape
    if B_kv != B:
        raise ValueError(f"incompatible shapes: q={tuple(q.shape)} selected_kv={tuple(selected_kv.shape)}")
    if tuple(w_k.shape) != (Compressed_Dim, H * Head_Dim) or tuple(w_v.shape) != (Compressed_Dim, H * Head_Dim):
        raise ValueError(
            f"triton_csa_forward expects w_k/w_v of shape ({Compressed_Dim}, {H * Head_Dim}), "
            f"got {tuple(w_k.shape)} and {tuple(w_v.shape)}"
        )
    if not triton_dim_ok(Head_Dim) or not triton_dim_ok(Compressed_Dim):
        raise ValueError(
            f"Triton CSA requires power-of-two head_dim and compressed_dim >= 16; "
            f"got head_dim={Head_Dim}, compressed_dim={Compressed_Dim}"
        )
    check_forward_only((q, selected_kv, w_k, w_v), "triton_csa_forward")
    check_no_tracing(q, "triton_csa_forward")

    q = q.contiguous()
    selected_kv = selected_kv.to(q.dtype).contiguous()
    w_k = w_k.to(q.dtype).contiguous()
    w_v = w_v.to(q.dtype).contiguous()

    out = torch.empty_like(q)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(Head_Dim)

    BLOCK_M, BLOCK_N = 32, 32
    grid = (triton.cdiv(L_q, BLOCK_M), B * H)

    _csa_forward_kernel[grid](
        q, selected_kv, w_k, w_v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        selected_kv.stride(0), selected_kv.stride(1), selected_kv.stride(2),
        w_k.stride(0), w_k.stride(1),
        w_v.stride(0), w_v.stride(1),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        B, H, L_q, TopK,
        Compressed_Dim=Compressed_Dim, Head_Dim=Head_Dim,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, SM_SCALE=sm_scale,
        IS_FP32=(q.dtype == torch.float32),
    )
    return out
