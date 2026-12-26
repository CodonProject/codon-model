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
from ..attention import validate_chunk_attention_params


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
        IS_CAUSAL: tl.constexpr, IS_FP32: tl.constexpr,
        HAS_WINDOW: tl.constexpr, WINDOW_SIZE: tl.constexpr,
        HAS_CHUNK: tl.constexpr, CHUNK_SIZE: tl.constexpr,
        HAS_CHUNK_WINDOW: tl.constexpr, CHUNK_WINDOW_SIZE: tl.constexpr,
        SINK_CHUNKS: tl.constexpr,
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

        # Key-block range this query block can attend: causal queries never see
        # keys after the block's last query, and a sliding window additionally
        # drops keys before the block's first query - window. Aligning the lower
        # bound down to BLOCK_N keeps every needed key while skipping whole
        # out-of-range KV blocks. Queries are right-bottom aligned with keys.
        q_base = N_CTX_KV - N_CTX_Q
        q_row_lo = start_m * BLOCK_M
        q_row_hi = tl.minimum(start_m * BLOCK_M + BLOCK_M, N_CTX_Q)
        q_pos_lo = q_base + q_row_lo
        q_pos_hi = q_base + q_row_hi - 1
        if IS_CAUSAL:
            k_hi = tl.minimum(N_CTX_KV, q_base + q_row_hi)
        else:
            k_hi = N_CTX_KV
        k_lo = 0
        if HAS_WINDOW:
            k_lo = tl.maximum(q_pos_lo - WINDOW_SIZE, 0)
            if not IS_CAUSAL:
                k_hi = tl.minimum(k_hi, q_base + q_row_hi + WINDOW_SIZE)
        if HAS_CHUNK:
            # Chunk causality: only keys up to the end of the block's last query
            # chunk can be attended (chunk 0 holds the first CHUNK_SIZE tokens).
            k_hi = tl.minimum(k_hi, (q_pos_hi // CHUNK_SIZE + 1) * CHUNK_SIZE)
            if HAS_CHUNK_WINDOW:
                if SINK_CHUNKS == 0:
                    first_chunk = tl.maximum(
                        q_pos_lo // CHUNK_SIZE - CHUNK_WINDOW_SIZE, 0
                    )
                    k_lo = tl.maximum(k_lo, first_chunk * CHUNK_SIZE)
        loop_lo = (k_lo // BLOCK_N) * BLOCK_N
        loop_hi = k_hi

        for start_n in range(loop_lo, loop_hi, BLOCK_N):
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
            q_pos = offs_m[:, None] + q_base
            if IS_CAUSAL:
                # Right-bottom aligned causal mask, matching apply_attention when L_q != L_kv
                qk = tl.where(cols[None, :] <= q_pos, qk, float("-inf"))
            if HAS_WINDOW:
                if IS_CAUSAL:
                    qk = tl.where(cols[None, :] >= q_pos - WINDOW_SIZE, qk, float("-inf"))
                else:
                    qk = tl.where(
                        tl.abs(cols[None, :] - q_pos) <= WINDOW_SIZE, qk, float("-inf")
                    )
            if HAS_CHUNK:
                q_chunk = q_pos // CHUNK_SIZE
                k_chunk = cols[None, :] // CHUNK_SIZE
                qk = tl.where(k_chunk <= q_chunk, qk, float("-inf"))
                if HAS_CHUNK_WINDOW:
                    keep_chunk = ((q_chunk - k_chunk) <= CHUNK_WINDOW_SIZE) | (
                        k_chunk < SINK_CHUNKS
                    )
                    qk = tl.where(keep_chunk, qk, float("-inf"))

            m_ij = tl.max(qk, 1)
            m_next = tl.maximum(m_i, m_ij)
            # A row can be fully masked in a block (window no longer reaches this
            # block's keys, or padded row): use a finite 0 reference for the
            # exponent so those rows contribute zero instead of NaN.
            m_safe = tl.where(m_next == float("-inf"), 0.0, m_next)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_next
            v = tl.load(v_ptrs, mask=cols[:, None] < N_CTX_KV, other=0.0)

            if IS_FP32:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

        acc = acc / l_i[:, None]
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX_Q)


    @triton.jit
    def _gqa_decode_kernel(
        Q, K, V, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vn, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        Z, H_q, H_kv, N_CTX_KV,
        BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
        GQA_GROUP: tl.constexpr, SM_SCALE: tl.constexpr,
        HAS_WINDOW: tl.constexpr, WINDOW_SIZE: tl.constexpr,
        HAS_CHUNK_WINDOW: tl.constexpr, CHUNK_SIZE: tl.constexpr,
        CHUNK_WINDOW_SIZE: tl.constexpr, SINK_CHUNKS: tl.constexpr,
    ):
        # One program per (batch, query head); the single query is a vector and
        # each KV block is loaded once per its program (no Q tiling, no KV
        # head expansion). Query is right-bottom aligned at key N_CTX_KV - 1.
        off_hz = tl.program_id(0)
        off_z = off_hz // H_q
        off_hq = off_hz % H_q
        off_hkv = off_hq // GQA_GROUP

        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        q = tl.load(
            Q + off_z * stride_qz + off_hq * stride_qh + offs_d * stride_qk
        ).to(tl.float32)

        # For a single query, causal and non-causal masks coincide: every key
        # has index <= N_CTX_KV - 1 = the query position. Only the window lower
        # bound can drop keys, so align the loop start down to a block boundary
        # and never scan earlier KV blocks.
        if HAS_WINDOW:
            first_key = tl.maximum(0, N_CTX_KV - 1 - WINDOW_SIZE)
        else:
            first_key = 0
        if HAS_CHUNK_WINDOW:
            if SINK_CHUNKS == 0:
                first_chunk = tl.maximum(
                    (N_CTX_KV - 1) // CHUNK_SIZE - CHUNK_WINDOW_SIZE, 0
                )
                first_key = tl.maximum(first_key, first_chunk * CHUNK_SIZE)
        loop_lo = (first_key // BLOCK_N) * BLOCK_N

        k_base = K + off_z * stride_kz + off_hkv * stride_kh
        v_base = V + off_z * stride_vz + off_hkv * stride_vh

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for start_n in range(loop_lo, N_CTX_KV, BLOCK_N):
            cols = start_n + offs_n
            mask = cols < N_CTX_KV
            if HAS_WINDOW:
                mask = mask & (cols >= first_key)
            if HAS_CHUNK_WINDOW:
                q_chunk = (N_CTX_KV - 1) // CHUNK_SIZE
                k_chunk = cols // CHUNK_SIZE
                mask = mask & (
                    ((q_chunk - k_chunk) <= CHUNK_WINDOW_SIZE)
                    | (k_chunk < SINK_CHUNKS)
                )
            k = tl.load(
                k_base + cols[:, None] * stride_kn + offs_d[None, :] * stride_kk,
                mask=mask[:, None], other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q[None, :] * k, axis=1) * SM_SCALE
            qk = tl.where(mask, qk, float("-inf"))
            m_ij = tl.max(qk, 0)
            m_next = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_next == float("-inf"), 0.0, m_next)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe)
            l_i = l_i * alpha + tl.sum(p, 0)
            m_i = m_next
            v = tl.load(
                v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk,
                mask=mask[:, None], other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)

        acc = acc / l_i
        tl.store(
            Out + off_z * stride_oz + off_hq * stride_oh + offs_d * stride_ok,
            acc.to(Out.dtype.element_ty),
        )


    @triton.jit
    def _gqa_decode_split_kernel(
        Q, K, V, PartAcc, PartM, PartL,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vn, stride_vk,
        stride_pz, stride_ph, stride_pd,
        stride_ms, stride_mh,
        stride_ls, stride_lh,
        Z, H_q, H_kv, N_CTX_KV, CHUNK,
        BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
        GQA_GROUP: tl.constexpr, SM_SCALE: tl.constexpr,
        HAS_WINDOW: tl.constexpr, WINDOW_SIZE: tl.constexpr,
        HAS_CHUNK_WINDOW: tl.constexpr, CHUNK_SIZE: tl.constexpr,
        CHUNK_WINDOW_SIZE: tl.constexpr, SINK_CHUNKS: tl.constexpr,
    ):
        # Flash-decoding style split: program (split, batch*head) computes
        # unnormalized softmax numerator `acc` and (m_i, l_i) over its key range.
        pid_s = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H_q
        off_hq = off_hz % H_q
        off_hkv = off_hq // GQA_GROUP

        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)
        q = tl.load(
            Q + off_z * stride_qz + off_hq * stride_qh + offs_d * stride_qk
        ).to(tl.float32)

        if HAS_WINDOW:
            first_key = tl.maximum(0, N_CTX_KV - 1 - WINDOW_SIZE)
        else:
            first_key = 0
        if HAS_CHUNK_WINDOW:
            if SINK_CHUNKS == 0:
                first_chunk = tl.maximum(
                    (N_CTX_KV - 1) // CHUNK_SIZE - CHUNK_WINDOW_SIZE, 0
                )
                first_key = tl.maximum(first_key, first_chunk * CHUNK_SIZE)
        split_lo = first_key + pid_s * CHUNK
        split_hi = tl.minimum(N_CTX_KV, split_lo + CHUNK)
        loop_lo = (split_lo // BLOCK_N) * BLOCK_N

        k_base = K + off_z * stride_kz + off_hkv * stride_kh
        v_base = V + off_z * stride_vz + off_hkv * stride_vh

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for start_n in range(loop_lo, split_hi, BLOCK_N):
            cols = start_n + offs_n
            mask = (cols >= split_lo) & (cols < split_hi)
            if HAS_CHUNK_WINDOW:
                q_chunk = (N_CTX_KV - 1) // CHUNK_SIZE
                k_chunk = cols // CHUNK_SIZE
                mask = mask & (
                    ((q_chunk - k_chunk) <= CHUNK_WINDOW_SIZE)
                    | (k_chunk < SINK_CHUNKS)
                )
            k = tl.load(
                k_base + cols[:, None] * stride_kn + offs_d[None, :] * stride_kk,
                mask=mask[:, None], other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q[None, :] * k, axis=1) * SM_SCALE
            qk = tl.where(mask, qk, float("-inf"))
            m_ij = tl.max(qk, 0)
            m_next = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_next == float("-inf"), 0.0, m_next)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe)
            l_i = l_i * alpha + tl.sum(p, 0)
            m_i = m_next
            v = tl.load(
                v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk,
                mask=mask[:, None], other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)

        tl.store(
            PartAcc + pid_s * stride_pz + off_hz * stride_ph + offs_d * stride_pd,
            acc,
        )
        tl.store(PartM + pid_s * stride_ms + off_hz * stride_mh, m_i)
        tl.store(PartL + pid_s * stride_ls + off_hz * stride_lh, l_i)


    @triton.jit
    def _gqa_decode_combine_kernel(
        PartAcc, PartM, PartL, Out,
        stride_pz, stride_ph, stride_pd,
        stride_ms, stride_mh,
        stride_ls, stride_lh,
        stride_oz, stride_oh, stride_ok,
        H_q, N_SPLITS,
        SPLITS_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        off_hz = tl.program_id(0)
        off_z = off_hz // H_q
        off_hq = off_hz % H_q
        offs_s = tl.arange(0, SPLITS_SIZE)
        offs_d = tl.arange(0, HEAD_DIM)
        s_mask = offs_s < N_SPLITS
        m = tl.load(
            PartM + offs_s * stride_ms + off_hz * stride_mh,
            mask=s_mask, other=float("-inf"),
        )
        l = tl.load(
            PartL + offs_s * stride_ls + off_hz * stride_lh,
            mask=s_mask, other=0.0,
        )
        m_max = tl.max(m, 0)
        w = tl.where(s_mask, tl.exp(m - m_max), 0.0)
        acc = tl.load(
            PartAcc + offs_s[:, None] * stride_pz + off_hz * stride_ph
            + offs_d[None, :] * stride_pd,
            mask=s_mask[:, None], other=0.0,
        )
        acc = tl.sum(acc * w[:, None], axis=0)
        l_sum = tl.sum(l * w, axis=0)
        out = acc / l_sum
        tl.store(
            Out + off_z * stride_oz + off_hq * stride_oh + offs_d * stride_ok,
            out.to(Out.dtype.element_ty),
        )


def triton_gqa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float = None,
    is_causal: bool = False,
    window_size: int = None,
    chunk_size: int = None,
    chunk_window_size: int = None,
    sink_chunks: int = 0,
) -> torch.Tensor:
    """Triton GQA / MHA forward (non-causal by default for backward compatibility).

    Forward-only kernel: no autograd, no export support. Supports fp16, bf16 and
    fp32 (IEEE fp32 math), power-of-two ``head_dim >= 16`` and
    ``num_heads % num_kv_heads == 0``.

    ``window_size`` (sliding window) has the same semantics as
    :func:`codon.ops.apply_attention`: causal queries attend to keys
    ``j in [p - window_size, p]``; non-causal ``|j - p| <= window_size``.
    A window covering the whole key range degenerates to the full/causal path.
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

    if window_size is not None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError(f"window_size must be an int or None, got {type(window_size).__name__}")
        if window_size < 0:
            raise ValueError(f"window_size must be >= 0, got {window_size}")
        if window_size >= L_kv - 1:
            window_size = None
    validate_chunk_attention_params(chunk_size, chunk_window_size, sink_chunks)
    sink_chunks = 0 if sink_chunks is None else sink_chunks
    if chunk_size is not None and chunk_size >= L_kv:
        chunk_size = None
        chunk_window_size = None
        sink_chunks = 0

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
        HAS_WINDOW=(window_size is not None),
        WINDOW_SIZE=(window_size if window_size is not None else 0),
        HAS_CHUNK=(chunk_size is not None),
        CHUNK_SIZE=(chunk_size if chunk_size is not None else 1),
        HAS_CHUNK_WINDOW=(chunk_window_size is not None),
        CHUNK_WINDOW_SIZE=(chunk_window_size if chunk_window_size is not None else 0),
        SINK_CHUNKS=sink_chunks,
    )
    return out


def triton_gqa_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float = None,
    is_causal: bool = False,
    window_size: int = None,
    chunk_size: int = None,
    chunk_window_size: int = None,
    sink_chunks: int = 0,
) -> torch.Tensor:
    """Triton GQA / MHA single-query (decode) forward.

    Same contract as :func:`triton_gqa_forward` (forward-only, fp16 / bf16 /
    fp32, power-of-two ``head_dim >= 16``, ``num_heads % num_kv_heads == 0``),
    but for a single query token (``q_len == 1``). One program per (batch,
    query head) loads the query as a vector and streams KV blocks, so grouped
    query heads read the shared KV head directly instead of expanding K/V.
    ``window_size`` skips KV blocks before ``L_kv - 1 - window_size``. For a
    single query ``is_causal`` does not change the result (all keys are at or
    before the right-bottom-aligned query position).
    """
    if not HAS_TRITON or not q.is_cuda:
        raise NotImplementedError("Triton GQA is not available or input is not CUDA tensor.")
    if q.dtype not in TRITON_ATTN_DTYPES:
        raise TypeError(
            f"triton_gqa_decode supports float16/bfloat16/float32, got {q.dtype}"
        )
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"triton_gqa_decode expects 4D q/k/v [B, H, L, D], got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )

    B, H_q, L_q, D = q.shape
    B_k, H_kv, L_kv, D_k = k.shape
    if B_k != B or D_k != D or tuple(v.shape) != (B_k, H_kv, L_kv, D):
        raise ValueError(
            f"incompatible shapes: q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}"
        )
    if L_q != 1:
        raise ValueError(f"triton_gqa_decode expects q_len == 1, got {L_q}")
    if L_kv < 1:
        raise ValueError("triton_gqa_decode requires at least one key/value token")
    if not triton_gqa_shape_ok(D, H_q, H_kv):
        raise ValueError(
            f"Triton GQA requires power-of-two head_dim >= 16 and num_heads % num_kv_heads == 0; "
            f"got head_dim={D}, num_heads={H_q}, num_kv_heads={H_kv}"
        )
    check_forward_only((q, k, v), "triton_gqa_decode")
    check_no_tracing(q, "triton_gqa_decode")

    if window_size is not None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError(f"window_size must be an int or None, got {type(window_size).__name__}")
        if window_size < 0:
            raise ValueError(f"window_size must be >= 0, got {window_size}")
        if window_size >= L_kv - 1:
            window_size = None
    validate_chunk_attention_params(chunk_size, chunk_window_size, sink_chunks)
    sink_chunks = 0 if sink_chunks is None else sink_chunks
    if chunk_size is not None and chunk_size >= L_kv:
        chunk_size = None
        chunk_window_size = None
        sink_chunks = 0

    q = q.contiguous()
    k = k.to(q.dtype).contiguous()
    v = v.to(q.dtype).contiguous()

    gqa_group = H_q // H_kv
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    BLOCK_N = 64 if D <= 128 else 32

    out = torch.empty_like(q)
    if window_size is None:
        first_key = 0
    else:
        first_key = max(0, L_kv - 1 - window_size)
    if chunk_window_size is not None and sink_chunks == 0:
        first_chunk = max(0, (L_kv - 1) // chunk_size - chunk_window_size)
        first_key = max(first_key, first_chunk * chunk_size)
    num_keys = L_kv - first_key
    # Long key ranges (full or wide-window decode) split keys across programs
    # so all SMs stay busy, then combine the fp32 partial softmax statistics.
    # Short ranges stay in the single-program kernel and avoid the combine pass.
    min_keys_per_split = BLOCK_N * 4
    num_splits = min(32, max(1, num_keys // min_keys_per_split))
    if num_splits > 1:
        chunk = ((num_keys + num_splits - 1) // num_splits + BLOCK_N - 1) // BLOCK_N * BLOCK_N
        num_splits = (num_keys + chunk - 1) // chunk
        part_acc = torch.empty((num_splits, B * H_q, D), dtype=torch.float32, device=q.device)
        part_m = torch.empty((num_splits, B * H_q), dtype=torch.float32, device=q.device)
        part_l = torch.empty((num_splits, B * H_q), dtype=torch.float32, device=q.device)
        _gqa_decode_split_kernel[(num_splits, B * H_q)](
            q, k, v, part_acc, part_m, part_l,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
            part_m.stride(0), part_m.stride(1),
            part_l.stride(0), part_l.stride(1),
            B, H_q, H_kv, L_kv, chunk,
            BLOCK_N=BLOCK_N, HEAD_DIM=D,
            GQA_GROUP=gqa_group, SM_SCALE=sm_scale,
            HAS_WINDOW=(window_size is not None),
            WINDOW_SIZE=(window_size if window_size is not None else 0),
            HAS_CHUNK_WINDOW=(chunk_window_size is not None),
            CHUNK_SIZE=(chunk_size if chunk_size is not None else 1),
            CHUNK_WINDOW_SIZE=(chunk_window_size if chunk_window_size is not None else 0),
            SINK_CHUNKS=sink_chunks,
        )
        _gqa_decode_combine_kernel[(B * H_q,)](
            part_acc, part_m, part_l, out,
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
            part_m.stride(0), part_m.stride(1),
            part_l.stride(0), part_l.stride(1),
            out.stride(0), out.stride(1), out.stride(3),
            H_q, num_splits,
            SPLITS_SIZE=triton.next_power_of_2(num_splits), HEAD_DIM=D,
        )
    else:
        grid = (B * H_q,)
        _gqa_decode_kernel[grid](
            q, k, v, out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            B, H_q, H_kv, L_kv,
            BLOCK_N=BLOCK_N, HEAD_DIM=D,
            GQA_GROUP=gqa_group, SM_SCALE=sm_scale,
            HAS_WINDOW=(window_size is not None),
            WINDOW_SIZE=(window_size if window_size is not None else 0),
            HAS_CHUNK_WINDOW=(chunk_window_size is not None),
            CHUNK_SIZE=(chunk_size if chunk_size is not None else 1),
            CHUNK_WINDOW_SIZE=(chunk_window_size if chunk_window_size is not None else 0),
            SINK_CHUNKS=sink_chunks,
        )
    return out
