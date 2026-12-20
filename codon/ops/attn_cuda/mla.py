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
    def _mla_forward_kernel(
        Q_c, Q_p, KV_latent, K_p, Out,
        stride_qcz, stride_qch, stride_qcm, stride_qck,
        stride_qpz, stride_qph, stride_qpm, stride_qpk,
        stride_kvz, stride_kvn, stride_kvk,
        stride_kpz, stride_kph, stride_kpn, stride_kpk,
        stride_oz, stride_oh, stride_om, stride_ok,
        W_kc, W_vc,
        stride_wkc_h, stride_wkc_d, stride_wkc_r,
        stride_wvc_h, stride_wvc_d, stride_wvc_r,
        B, H, L_q, L_kv,
        D_c: tl.constexpr, D_p: tl.constexpr, R_kv: tl.constexpr, D: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        SM_SCALE: tl.constexpr, IS_CAUSAL: tl.constexpr, IS_FP32: tl.constexpr
    ):
        start_m = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H
        off_h = off_hz % H

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_dc = tl.arange(0, D_c)
        offs_dp = tl.arange(0, D_p)
        offs_r = tl.arange(0, R_kv)
        offs_d = tl.arange(0, D)

        qc_ptrs = Q_c + off_z * stride_qcz + off_h * stride_qch + (offs_m[:, None] * stride_qcm + offs_dc[None, :] * stride_qck)
        qp_ptrs = Q_p + off_z * stride_qpz + off_h * stride_qph + (offs_m[:, None] * stride_qpm + offs_dp[None, :] * stride_qpk)

        qc = tl.load(qc_ptrs, mask=offs_m[:, None] < L_q, other=0.0)
        qp = tl.load(qp_ptrs, mask=offs_m[:, None] < L_q, other=0.0)

        # W_kc: [H, D_c, R_kv] -> per-head [D_c, R_kv]
        wk = tl.load(W_kc + off_h * stride_wkc_h + offs_dc[:, None] * stride_wkc_d + offs_r[None, :] * stride_wkc_r)
        # W_vc: [H, D, R_kv] -> per-head [R_kv, D]
        wv = tl.load(W_vc + off_h * stride_wvc_h + offs_r[:, None] * stride_wvc_r + offs_d[None, :] * stride_wvc_d)
        if IS_FP32:
            wk = wk.to(tl.float32)
            wv = wv.to(tl.float32)

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        if IS_FP32:
            qk_c = tl.dot(qc, wk, input_precision="ieee")          # [M, R_kv]
        else:
            qk_c = tl.dot(qc, wk).to(qc.dtype)                     # [M, R_kv]

        for start_n in range(0, L_kv, BLOCK_N):
            cols = start_n + offs_n
            kv_ptrs = KV_latent + off_z * stride_kvz + (offs_r[:, None] * stride_kvk + cols[None, :] * stride_kvn)
            kp_ptrs = K_p + off_z * stride_kpz + off_h * stride_kph + (offs_dp[:, None] * stride_kpk + cols[None, :] * stride_kpn)

            kv_lat = tl.load(kv_ptrs, mask=cols[None, :] < L_kv, other=0.0)    # [R_kv, N]
            kp = tl.load(kp_ptrs, mask=cols[None, :] < L_kv, other=0.0)        # [D_p, N]

            if IS_FP32:
                qk_lat = tl.dot(qk_c, kv_lat, input_precision="ieee")
                qk_p = tl.dot(qp, kp, input_precision="ieee")
            else:
                qk_lat = tl.dot(qk_c, kv_lat)
                qk_p = tl.dot(qp, kp)

            qk = (qk_lat + qk_p) * SM_SCALE
            qk = tl.where(offs_m[:, None] < L_q, qk, float("-inf"))
            qk = tl.where(cols[None, :] < L_kv, qk, float("-inf"))
            if IS_CAUSAL:
                # Right-bottom aligned causal mask, matching apply_attention when L_q != L_kv
                qk = tl.where(cols[None, :] <= (offs_m[:, None] + L_kv - L_q), qk, float("-inf"))

            m_ij = tl.max(qk, 1)
            m_next = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_next)
            p = tl.exp(qk - m_next[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_next

            if IS_FP32:
                v = tl.dot(tl.trans(kv_lat), wv, input_precision="ieee")     # [N, D]
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                v = tl.dot(tl.trans(kv_lat), wv).to(qc.dtype)                 # [N, D]
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

        acc = acc / l_i[:, None]
        o_ptrs = Out + off_z * stride_oz + off_h * stride_oh + (offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok)
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < L_q)


def triton_mla_forward(
    q_c: torch.Tensor,
    q_p: torch.Tensor,
    kv_latent: torch.Tensor,
    k_p: torch.Tensor,
    w_kc: torch.Tensor,
    w_vc: torch.Tensor,
    sm_scale: float = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Triton MLA forward; ``w_kc`` is [H, D_c, R_kv], ``w_vc`` is [H, D, R_kv]."""
    if not HAS_TRITON or not q_c.is_cuda:
        raise NotImplementedError("Triton MLA is not available or input is not CUDA tensor.")
    if q_c.dtype not in TRITON_ATTN_DTYPES:
        raise TypeError(f"triton_mla_forward supports float16/bfloat16/float32, got {q_c.dtype}")
    if q_c.dim() != 4 or q_p.dim() != 4 or kv_latent.dim() != 3 or k_p.dim() != 4 or w_kc.dim() != 3 or w_vc.dim() != 3:
        raise ValueError(
            "triton_mla_forward expects q_c/q_p/k_p [B,H,L,D], kv_latent [B,L,R], "
            "w_kc [H,D_c,R], w_vc [H,D,R]"
        )

    B, H, L_q, D_c = q_c.shape
    B_p, H_p, L_q_p, D_p = q_p.shape
    B_kv, L_kv, R_kv = kv_latent.shape
    D = D_c + D_p
    if B_p != B or H_p != H or L_q_p != L_q:
        raise ValueError(f"incompatible q_c/q_p shapes: {tuple(q_c.shape)} vs {tuple(q_p.shape)}")
    if B_kv != B or tuple(k_p.shape) != (B, H, L_kv, D_p):
        raise ValueError(f"incompatible kv_latent/k_p shapes: {tuple(kv_latent.shape)} vs {tuple(k_p.shape)}")
    if tuple(w_kc.shape) != (H, D_c, R_kv) or tuple(w_vc.shape) != (H, D, R_kv):
        raise ValueError(
            f"triton_mla_forward expects w_kc=({H}, {D_c}, {R_kv}) and w_vc=({H}, {D}, {R_kv}), "
            f"got {tuple(w_kc.shape)} and {tuple(w_vc.shape)}"
        )
    if not (triton_dim_ok(D_c) and triton_dim_ok(D_p) and triton_dim_ok(R_kv) and triton_dim_ok(D)):
        raise ValueError(
            f"Triton MLA requires power-of-two D_c, D_p, R_kv and D_c+D_p >= 16; "
            f"got D_c={D_c}, D_p={D_p}, R_kv={R_kv}, D={D}"
        )
    check_forward_only((q_c, q_p, kv_latent, k_p, w_kc, w_vc), "triton_mla_forward")
    check_no_tracing(q_c, "triton_mla_forward")

    q_c = q_c.contiguous()
    q_p = q_p.to(q_c.dtype).contiguous()
    kv_latent = kv_latent.to(q_c.dtype).contiguous()
    k_p = k_p.to(q_c.dtype).contiguous()
    w_kc = w_kc.to(q_c.dtype).contiguous()
    w_vc = w_vc.to(q_c.dtype).contiguous()

    out = torch.empty(B, H, L_q, D, device=q_c.device, dtype=q_c.dtype)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    BLOCK_M, BLOCK_N = 32, 32
    grid = (triton.cdiv(L_q, BLOCK_M), B * H)

    _mla_forward_kernel[grid](
        q_c, q_p, kv_latent, k_p, out,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        q_p.stride(0), q_p.stride(1), q_p.stride(2), q_p.stride(3),
        kv_latent.stride(0), kv_latent.stride(1), kv_latent.stride(2),
        k_p.stride(0), k_p.stride(1), k_p.stride(2), k_p.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        w_kc, w_vc,
        w_kc.stride(0), w_kc.stride(1), w_kc.stride(2),
        w_vc.stride(0), w_vc.stride(1), w_vc.stride(2),
        B, H, L_q, L_kv,
        D_c=D_c, D_p=D_p, R_kv=R_kv, D=D,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, SM_SCALE=sm_scale,
        IS_CAUSAL=bool(is_causal), IS_FP32=(q_c.dtype == torch.float32),
    )
    return out
