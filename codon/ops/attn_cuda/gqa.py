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
    triton_gqa_shape_ok,
)


if HAS_TRITON:
    @triton.jit
    def _gqa_forward_kernel(
        Q, K, V, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vn, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        Z, H_q, H_kv, N_CTX_Q, N_CTX_KV,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
        GQA_GROUP: tl.constexpr, SM_SCALE: tl.constexpr,
        IS_CAUSAL: tl.constexpr, IS_FP32: tl.constexpr
    ):
        start_m = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H_q
        off_hq = off_hz % H_q
        off_hkv = off_hq // GQA_GROUP

        q_offset = off_z * stride_qz + off_hq * stride_qh
        k_offset = off_z * stride_kz + off_hkv * stride_kh
        v_offset = off_z * stride_vz + off_hkv * stride_vh
        o_offset = off_z * stride_oz + off_hq * stride_oh

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = Q + q_offset + (offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk)
        o_ptrs = Out + o_offset + (offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok)

        q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX_Q, other=0.0)

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, N_CTX_KV, BLOCK_N):
            cols = start_n + offs_n
            k_ptrs = K + k_offset + (cols[None, :] * stride_kn + offs_d[:, None] * stride_kk)
            v_ptrs = V + v_offset + (cols[:, None] * stride_vn + offs_d[None, :] * stride_vk)

            k = tl.load(k_ptrs, mask=cols[None, :] < N_CTX_KV, other=0.0)

            if IS_FP32:
                qk = tl.dot(q, k, input_precision="ieee") * SM_SCALE
            else:
                qk = tl.dot(q, k) * SM_SCALE
            qk = tl.where(offs_m[:, None] < N_CTX_Q, qk, float("-inf"))
            qk = tl.where(cols[None, :] < N_CTX_KV, qk, float("-inf"))
            if IS_CAUSAL:
                # Right-bottom aligned causal mask, matching apply_attention when L_q != L_kv
                qk = tl.where(cols[None, :] <= (offs_m[:, None] + N_CTX_KV - N_CTX_Q), qk, float("-inf"))

            m_ij = tl.max(qk, 1)
            m_next = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_next)
            p = tl.exp(qk - m_next[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_next
            v = tl.load(v_ptrs, mask=cols[:, None] < N_CTX_KV, other=0.0)

            if IS_FP32:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

        acc = acc / l_i[:, None]
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX_Q)


def triton_gqa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Triton GQA / MHA forward (non-causal by default for backward compatibility).

    Forward-only kernel: no autograd, no export support. Supports fp16, bf16 and
    fp32 (IEEE fp32 math), power-of-two ``head_dim >= 16`` and
    ``num_heads % num_kv_heads == 0``.
    """
    if not HAS_TRITON or not q.is_cuda:
        raise NotImplementedError("Triton GQA is not available or input is not CUDA tensor.")
    if q.dtype not in TRITON_ATTN_DTYPES:
        raise TypeError(
            f"triton_gqa_forward supports float16/bfloat16/float32, got {q.dtype}"
        )
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"triton_gqa_forward expects 4D q/k/v [B, H, L, D], got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )

    B, H_q, L_q, D = q.shape
    B_k, H_kv, L_kv, D_k = k.shape
    if B_k != B or D_k != D or tuple(v.shape) != (B_k, H_kv, L_kv, D):
        raise ValueError(
            f"incompatible shapes: q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}"
        )
    if not triton_gqa_shape_ok(D, H_q, H_kv):
        raise ValueError(
            f"Triton GQA requires power-of-two head_dim >= 16 and num_heads % num_kv_heads == 0; "
            f"got head_dim={D}, num_heads={H_q}, num_kv_heads={H_kv}"
        )
    check_forward_only((q, k, v), "triton_gqa_forward")
    check_no_tracing(q, "triton_gqa_forward")

    q = q.contiguous()
    k = k.to(q.dtype).contiguous()
    v = v.to(q.dtype).contiguous()

    gqa_group = H_q // H_kv
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    out = torch.empty_like(q)
    BLOCK_M = 32
    BLOCK_N = 32

    grid = (triton.cdiv(L_q, BLOCK_M), B * H_q)

    _gqa_forward_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        B, H_q, H_kv, L_q, L_kv,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
        GQA_GROUP=gqa_group, SM_SCALE=sm_scale,
        IS_CAUSAL=bool(is_causal), IS_FP32=(q.dtype == torch.float32),
    )
    return out
