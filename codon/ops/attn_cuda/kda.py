'''
Kimi Delta Attention (KDA) operator set.

KDA replaces Gated DeltaNet's per-head scalar forget gate with a per-channel diagonal forget gate:

    S_t = (I - β_t k_t k_tᵀ) Diag(α_t) S_{t-1} + β_t k_t v_tᵀ
    o_t = q_tᵀ S_t

alpha_t ∈ R^{Dk} (per channel), g_t = log alpha_t <= 0; GDN is the special case where alpha_t is a scalar (identical across channels).

Two implementations, numerically equivalent (error < 1e-5 in fp32, provided q/k are L2-normalised:
the well-conditioning of the WY forward substitution relies on |k_c·k_j| <= 1, which callers guarantee with F.normalize):
- recurrent_kimi_delta_rule: token-by-token recurrence (decode / L == 1)
  - chunk_kimi_delta_rule: chunk-wise parallel (training / prefill; Triton in-chunk decay kernel on CUDA,
    pure torch elsewhere and under torch.compile / export)

The chunked version mirrors gdn.py's structure (WY representation + triangular solve + cross-chunk online scan); only the
in-chunk C×C decay kernel differs:
  - GDN's exp(gamma_c - gamma_j) is a scalar and broadcasts straight to [.., C, C];
  - KDA's exp(gamma_c - gamma_j) is per channel, and splitting it into exp(gamma_c)·exp(-gamma_j) before multiplying
    overflows: after accumulation gamma reaches ~-1e2, so exp(-gamma_j) blows up to inf.

So the in-chunk kernel uses binary splitting by powers of two for KDA instead of a full-block factorisation: for any element (c, j) of the lower triangle with c > j,
take s = 2^k as the first binary bit where c and j differ; c then lies in the lower half of some 2s-aligned block and j in the
upper half of the same block. Using the last row's gamma of the column block as reference r, split exp(gamma_c - gamma_j) into exp(gamma_c - r)·exp(r - gamma_j).
gamma is monotonically non-increasing along the token axis, so gamma_c <= r when c lies after the column block and gamma_j >= r when j lies inside it; both factors
are <= 1 - no overflow, no clamp, and an exact product. s = 1, 2, 4, ..., C/2 covers every element of the
lower triangle exactly once, the whole C×C decay kernel is batched matmul, and the diagonal q_c·k_c is added separately.

Performance notes (measured here: one kernel launch ≈ 320 us on Windows/WDDM):
  1. The old "64 iterations per column + python loop per chunk" version issued hundreds of kernels per forward -
     324 ms at L=2048. The in-chunk kernel now uses binary-split matmuls and hands the cross-chunk recurrence to
     `codon.ops.scan.linear_recurrence_scan` (Triton scan kernel on CUDA, Hillis-Steele torch fallback elsewhere),
     bringing the same shape down to ~5 ms.
  2. All triangular solves go through `linalg.solve_unit_lower`, which upcasts to fp32 internally (on CUDA
     `triangular_solve_cuda` does not support bf16), so this operator now **accepts bf16 input**
     (computing in fp32 and casting the result back to the input dtype).
  3. With `chunk_size=None` the size is derived from the sequence length (64 up to 768, 256 from 3072, else 128);
     short sequences are launch-bound and long ones block-count-bound, and the auto setting lands near the measured optimum.
  4. On CUDA fp32 inputs the in-chunk C x C decay kernel (attn/coll) is a fused Triton kernel (`kda_triton.py`,
     tile-wise off-diagonal + in-kernel binary split on the diagonal; one launch per forward/backward), selected
     automatically by `backend="auto"`. It cuts the whole operator at L=512/2048 by 2.6x/1.24x forward and
     3.25x/1.81x fwd+bwd vs the pure-torch binary split; `torch.compile` tracing falls back to the torch path.
     Fallback also applies to non-CUDA, non-fp32 inputs, meta/export tracing and Dk > 256.
'''
import functools

import torch
import torch.nn.functional as F

from ..scan import linear_recurrence_scan
from ..meta import is_exporting, is_meta
from .linalg import solve_unit_lower
from .kda_triton import HAS_TRITON, in_chunk_decay_triton, _launch_params


def _disable_autocast(fn):
    '''Force the operator to always compute in an explicit dtype (fp32).

    If the caller wraps this in `torch.autocast('cuda', bf16)` (the usual training setup), the `@` inside the operator
    is on the autocast whitelist and gets downcast to bf16 with a bf16 result, conflicting with the explicit fp32 intermediates
    (`attn = q.new_zeros(...)`, `torch.eye(...)`) - the symptom being
    `Index put requires the source and destination dtypes match`.
    '''

    @functools.wraps(fn)
    def wrapper(q, k, v, beta, g, *args, **kwargs):
        with torch.autocast(device_type=q.device.type, enabled=False):
            return fn(q, k, v, beta, g, *args, **kwargs)

    return wrapper


# Thresholds for the automatic chunk_size (see `_auto_chunk_size`)
_AUTO_CHUNK_SMALL = 64
_AUTO_CHUNK_MID = 128
_AUTO_CHUNK_LARGE = 256


def _auto_chunk_size(L: int) -> int:
    '''Pick chunk_size from the sequence length (measured optimum, see the tables in docs/block/kda.md).'''
    if L <= 768:
        return _AUTO_CHUNK_SMALL
    if L >= 3072:
        return _AUTO_CHUNK_LARGE
    return _AUTO_CHUNK_MID


# ============================================================
# Token-by-token recurrence (decode path)
# ============================================================
@_disable_autocast
def recurrent_kimi_delta_rule(q, k, v, beta, g, S=None):
    '''
    Token-by-token recurrence (decode path).

    Args:
        q, k: (B, H, L, Dk)
        v: (B, H, L, Dv)
        beta: (B, H, L) write strength
        g: (B, H, L, Dk) per-channel log decay, g = log(alpha) <= 0
        S: (B, H, Dk, Dv) initial state; None means all zeros

    Returns:
        o: (B, H, L, Dv), S: (B, H, Dk, Dv)
    '''
    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    if S is None:
        S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for t in range(L):
        S = S * g[:, :, t].exp()[..., None]                    # per-channel forget
        kt, vt = k[:, :, t], v[:, :, t]
        bt = beta[:, :, t, None]
        v_old = (kt.unsqueeze(-2) @ S).squeeze(-2)             # read the old value k^T S
        delta = bt * (vt - v_old)                              # delta rule
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((q[:, :, t].unsqueeze(-2) @ S).squeeze(-2))
    return torch.stack(outs, dim=2), S


# ============================================================
# Chunk-wise parallel (training / prefill path)
# ============================================================
def _in_chunk_decay_torch(q, k, g):
    '''Pure-torch in-chunk C x C decay kernel (binary splitting, pure matmul).

    A[c, j] = sum_d q_c * exp(gamma_c - gamma_j) * k_j (c >= j, including the diagonal),
    coll has the same shape but with the row factor replaced by k_c and only the strict lower triangle.
    For any c > j, let s = 2^k be the first binary bit where c and j differ; c then lies in the lower half of
    some 2s-aligned block and j in the upper half of the same block, so take the reference point
    r = gamma[last row of the column block]:
        exp(gamma_c - gamma_j) = exp(gamma_c - r) * exp(r - gamma_j)
    gamma is monotonically non-increasing along tokens, so both factors are <= 1: no clamp, no overflow, and
    the product is exact. s = 1, 2, 4, ..., C/2 covers every element of the lower triangle exactly once.
    '''
    B, H, N, C, Dk = q.shape
    # Small tiles fit a direct pairwise decay. Avoid the compiled scatter loop
    # and the rounding of two exponentials around a block pivot.
    if C <= 64 and Dk <= 32 and q.numel() * C <= 1048576:
        pos = torch.arange(C, device=q.device)
        lower = pos[:, None] > pos[None, :]
        delta = g.unsqueeze(-2) - g.unsqueeze(-3)
        decay = delta.masked_fill(~lower.unsqueeze(-1), -torch.inf).exp()
        keys = k.unsqueeze(-3) * decay
        attn = (q.unsqueeze(-2) * keys).sum(-1)
        coll = (k.unsqueeze(-2) * keys).sum(-1)
        return attn + torch.diag_embed((q * k).sum(-1)), coll
    dev = q.device
    attn = q.new_zeros(B, H, N, C, C)
    coll = q.new_zeros(B, H, N, C, C)
    s = 1
    while s < C:
        m = C // (2 * s)
        q_blocks = q.view(B, H, N, C // s, s, Dk)
        k_blocks = k.view(B, H, N, C // s, s, Dk)
        g_blocks = g.view(B, H, N, C // s, s, Dk)
        q_row = q_blocks[:, :, :, 1::2]                        # lower half [B,H,N,m,s,Dk]
        k_row = k_blocks[:, :, :, 1::2]
        g_row = g_blocks[:, :, :, 1::2]
        k_col = k_blocks[:, :, :, 0::2]                        # upper half
        g_col = g_blocks[:, :, :, 0::2]
        r = g_col[..., -1:, :]                                 # last-row gamma of the column block
        dr = (g_row - r).exp()                                 # <= 1
        dc = (r - g_col).exp()                                 # <= 1
        k_col_t = (k_col * dc).transpose(-1, -2)               # [B,H,N,m,Dk,s]
        # row block = odd index (lower half), column block = the even index of the same pair (upper half)
        ids = torch.arange(m, device=dev)
        row_ids = 2 * ids + 1
        col_ids = 2 * ids
        av = attn.view(B, H, N, C // s, s, C // s, s)
        cv = coll.view(B, H, N, C // s, s, C // s, s)
        av[:, :, :, row_ids, :, col_ids, :] = ((q_row * dr) @ k_col_t).permute(3, 0, 1, 2, 4, 5)
        cv[:, :, :, row_ids, :, col_ids, :] = ((k_row * dr) @ k_col_t).permute(3, 0, 1, 2, 4, 5)
        del q_row, k_row, g_row, k_col, g_col, r, dr, dc, k_col_t, av, cv
        del q_blocks, k_blocks, g_blocks
        s *= 2
    # diagonal A[c, c] = q_c . k_c (coll keeps a zero diagonal)
    diag_qk = (q * k).sum(-1)                                  # [B,H,N,C]
    return attn + torch.diag_embed(diag_qk), coll


def _in_chunk_decay(q, k, g, backend="auto"):
    '''Dispatch the in-chunk decay kernel between the Triton kernel and the pure-torch reference.

    backend: "auto" (Triton when eligible), "triton" (force, raise if ineligible), "torch" (reference).
    The Triton kernel is used only for fp32 CUDA inputs outside export and torch.compile tracing; the
    custom autograd Function would otherwise break tracing / inductor fusion.
    '''
    if backend not in ("auto", "triton", "torch"):
        raise ValueError(f"backend must be 'auto', 'triton' or 'torch', got {backend!r}")
    exporting = is_exporting() or is_meta(q) or is_meta(k) or is_meta(g)
    compiling = torch.compiler.is_compiling() if hasattr(torch, "compiler") else False
    B, H, N, C, Dk = q.shape
    eligible = (
        backend != "torch"
        and not exporting
        and not compiling
        and HAS_TRITON
        and q.is_cuda and k.is_cuda and g.is_cuda
        and q.dtype == torch.float32 and k.dtype == torch.float32 and g.dtype == torch.float32
        and _launch_params(C, Dk) is not None
    )
    if backend == "triton" and not eligible:
        raise RuntimeError(
            "triton KDA in-chunk decay requires CUDA fp32 inputs, a Triton installation, "
            "no export/compile tracing, and Dk <= 256"
        )
    if eligible:
        return in_chunk_decay_triton(q, k, g)
    return _in_chunk_decay_torch(q, k, g)


@_disable_autocast
def chunk_kimi_delta_rule(q, k, v, beta, g, S=None, chunk_size=None, tile_size=None, backend="auto"):
    '''
    Chunk-wise parallel (training / prefill path), numerically equivalent to the recurrent version.

    Shapes are the same as recurrent_kimi_delta_rule; g is the (B, H, L, Dk) per-channel log decay.
    Derivation: appendix C of the KDA paper (arXiv:2510.26692): with ǩ = exp(γ)⊙k and
    k̂ = exp(-γ)⊙k, solve in-chunk (I + M)W = β⊙ǩ and (I + M)U = β⊙v,
    where M[c, j] = β_c (ǩ_c·k̂_j) is strictly lower triangular, then per chunk:
        z = U - W S,  o = q̂ S + A z,  S ← exp(γ_L)⊙S + K→ᵀ z

    Implementation:
      - the in-chunk kernels (attn / coll) use binary splitting by powers of two: for c > j take s = 2^k (the first binary bit where
        c and j differ) plus the reference point r = gamma[last row of the column block], splitting exp(gamma_c - gamma_j) into
            exp(γ_c - r)·exp(r - γ_j)
        gamma is monotonically non-increasing along the sequence, so both factors are <= 1: no clamp and no overflow. The lower
        triangle is covered once by s = 1, 2, ..., C/2, all batched matmul (the diagonal q_c·k_c is added separately);
      - W/U are solved together in one `solve_unit_lower` call (right-hand sides concatenated along the channel axis);
      - the cross-chunk recurrence `S_{i+1} = A_tilde_i S_i + B_tilde_i` is delegated to a parallel prefix scan.

    Args:
        chunk_size: None means derive it from L (64 / 128 / 256, see `_auto_chunk_size`).
        tile_size: width of the old two-level tiling, no longer used (kept for call compatibility).
        backend: in-chunk decay kernel backend: "auto" (Triton on CUDA fp32 when eligible, pure torch
            otherwise), "triton" or "torch".
    '''
    orig_dtype = q.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    if orig_dtype != compute_dtype:
        q, k, v, beta, g = (t.float() for t in (q, k, v, beta, g))
        S = None if S is None else S.float()

    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    C = _auto_chunk_size(L) if chunk_size is None else int(chunk_size)
    pad = (C - L % C) % C
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        beta = F.pad(beta, (0, pad))
        g = F.pad(g, (0, 0, 0, pad))                          # [B,H,L,Dk], pad the sequence axis
    N = (L + pad) // C

    q = q.reshape(B, H, N, C, Dk)
    k = k.reshape(B, H, N, C, Dk)
    v = v.reshape(B, H, N, C, Dv)
    beta = beta.reshape(B, H, N, C)
    g = g.reshape(B, H, N, C, Dk).cumsum(-2)                   # cumulative in-chunk log-decay γ

    dev = q.device
    eye_c = torch.eye(C, device=dev, dtype=q.dtype)
    eye_k = torch.eye(Dk, device=dev, dtype=q.dtype)

    g_last = g[..., -1:, :]                                   # [B,H,N,1,Dk]
    q_act = q * g.exp()                                       # q̂ = exp(γ)⊙q
    k_act = k * g.exp()                                       # ǩ = exp(γ)⊙k
    k_fwd = k * (g_last - g).exp()                            # K→ = exp(γ_L-γ)⊙k

    # ---- in-chunk C×C decay kernel (Triton kernel on CUDA fp32, binary-split torch fallback) ---- #
    attn, coll = _in_chunk_decay(q, k, g, backend)

    M = coll * beta.unsqueeze(-1)                             # multiply rows by β_c
    Lm = M + eye_c
    rhs = torch.cat([beta.unsqueeze(-1) * k_act, beta.unsqueeze(-1) * v], dim=-1)
    WU = solve_unit_lower(Lm, rhs)
    W = WU[..., :Dk]
    U = WU[..., Dk:]
    del coll, M, Lm, rhs, WU

    # cross-chunk recurrence S_{i+1} = A_tilde_i S_i + B_tilde_i
    k_fwd_t = k_fwd.transpose(-1, -2)                          # [B,H,N,Dk,C]
    decay_last = g_last.exp().squeeze(-2)                      # [B,H,N,Dk]
    A_tilde = decay_last[..., :, None] * eye_k - k_fwd_t @ W   # diag(exp(γ_L)) - K→ᵀW
    B_tilde = k_fwd_t @ U                                      # K→ᵀU
    P, S_final = linear_recurrence_scan(A_tilde, B_tilde, S)   # P: [B,H,N,Dk,Dv]

    z = U - W @ P                                              # corrected write values
    o = q_act @ P + attn @ z                                   # q̂ S + A z
    o = o.reshape(B, H, N * C, Dv)[:, :, :L]
    return o.to(orig_dtype), S_final.to(orig_dtype)
