'''
Gated DeltaNet operator set.

Three implementations, numerically equivalent (err < 1e-6 in float32):
  - recurrent_gated_delta_rule: token-by-token recurrence (decode)
  - chunk_gated_delta_rule: chunk-wise parallel (training / prefill, pure torch)
  - chunk_gated_delta_rule_triton: historical entry point of the same implementation (see below)

The cross-chunk state recurrence S_{i+1} = A_tilde_i @ S_i + B_tilde_i is a first-order linear recurrence (sequence dependent).
The old version advanced one chunk at a time in a python for loop, firing 4~5 kernels per chunk; on this machine
(Windows/WDDM) a single kernel launch costs ~320 us, so at L=2048 that loop alone took 70 ms. It now goes through
the shared `linear_recurrence_scan` operator (`codon.ops.scan`: one Triton scan kernel per forward / backward on CUDA,
Hillis-Steele torch fallback otherwise).

Since then `chunk_gated_delta_rule_triton` is no longer a separate implementation: the old Triton kernel down-cast the
accumulator of the cross-iteration `tl.dot` to tf32, which degraded accuracy (see the _s_scan notes in git history),
while the pure-torch parallel scan already reduced the kernel count of this step to very few, so both share one path.
This name is only kept so that existing imports keep working.
'''
import functools

import torch
import torch.nn.functional as F

from ..scan import linear_recurrence_scan
from .linalg import solve_unit_lower

try:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def _disable_autocast(fn):
    '''Force the operator to always compute in an explicit dtype (fp32 / fp64).

    Mirrors ``kda._disable_autocast``: inside ``torch.autocast`` the matmuls are
    on the autocast whitelist and would be downcast to bf16/fp16, conflicting
    with the explicit compute-dtype intermediates of the chunk implementation.
    '''

    @functools.wraps(fn)
    def wrapper(q, k, v, beta, g, *args, **kwargs):
        with torch.autocast(device_type=q.device.type, enabled=False):
            return fn(q, k, v, beta, g, *args, **kwargs)

    return wrapper


# ============================================================
# Token-by-token recurrence (for decoding)
# ============================================================
@_disable_autocast
def recurrent_gated_delta_rule(q, k, v, beta, g, S=None):
    """
    Token-by-token recurrence (for decoding).
    q,k: (B,H,L,Dk)  v: (B,H,L,Dv)  beta,g: (B,H,L)  g = log(alpha) <= 0
    S: (B,H,Dk,Dv)
    """
    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    if S is None:
        S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for t in range(L):
        S = S * g[:, :, t].exp()[..., None, None]                       # forget
        kt, vt = k[:, :, t], v[:, :, t]
        bt = beta[:, :, t, None]
        v_old = (kt.unsqueeze(-2) @ S).squeeze(-2)                      # read out the old value k^T S
        delta = bt * (vt - v_old)                                       # delta rule
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((q[:, :, t].unsqueeze(-2) @ S).squeeze(-2))
    return torch.stack(outs, dim=2), S


# ============================================================
# Chunk-wise parallel (for training / prefill)
# ============================================================
@_disable_autocast
def _chunk_gated_delta_rule(q, k, v, beta, g, S=None, chunk_size=64):
    '''Common implementation of the chunk version.

    Compute dtype is fp32 for fp16/bf16/fp32 inputs and fp64 for fp64 inputs;
    the output is cast back to the input dtype.
    '''
    orig_dtype = q.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    if orig_dtype != compute_dtype:
        q, k, v, beta, g = (t.float() for t in (q, k, v, beta, g))
        S = None if S is None else S.float()

    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    C = chunk_size
    pad = (C - L % C) % C
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        beta, g = (F.pad(t, (0, pad)) for t in (beta, g))
    N = (L + pad) // C

    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]
    q, k, v_beta, k_beta = (t.reshape(B, H, N, C, -1) for t in (q, k, v_beta, k_beta))
    v = v.reshape(B, H, N, C, Dv)
    g = g.reshape(B, H, N, C).cumsum(-1)                                # cumulative in-chunk log-decay gamma

    dev = q.device
    tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev))
    strict_tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev), diagonal=-1)
    eye_c = torch.eye(C, device=dev, dtype=q.dtype)
    eye_k = torch.eye(Dk, device=dev, dtype=q.dtype)

    # D_ij = exp(gamma_i - gamma_j) (i>=j), upper triangle is 0; [B,H,N,C,C] is small, done in one shot
    decay_mask = (g[..., :, None] - g[..., None, :]).masked_fill(~tril, float("-inf")).exp()

    # ---- in-chunk WY: a single triangular solve yields both W / U ----
    # A is strictly lower-triangular (nilpotent), M = I - A is unit lower-triangular; concatenate the right-hand sides by channel and solve once
    A = -(k_beta @ k.transpose(-1, -2)) * decay_mask
    A = A.masked_fill(~strict_tril, 0.0)
    M = eye_c - A
    rhs = torch.cat([k_beta * g.exp()[..., None], v_beta], dim=-1)      # [B,H,N,C,Dk+Dv]
    WU = solve_unit_lower(M, rhs)
    W, U = WU[..., :Dk], WU[..., Dk:]

    # ---- cross-chunk recurrence S_{i+1} = A_tilde_i S_i + B_tilde_i ----
    if S is None:
        S = q.new_zeros(B, H, Dk, Dv)
    Mmat = k * (g[..., -1:] - g).exp()[..., None]                       # K→ = exp(γ_L-γ)⊙k
    Mmat_t = Mmat.transpose(-1, -2)                                     # [B,H,N,Dk,C]
    decay_last = g[..., -1].exp()                                       # [B,H,N]
    A_tilde = decay_last[..., None, None] * eye_k - Mmat_t @ W
    B_tilde = Mmat_t @ U
    P, S_final = linear_recurrence_scan(A_tilde, B_tilde, S)            # P: [B,H,N,Dk,Dv]

    # ---- output ----
    attn = (q @ k.transpose(-1, -2)) * decay_mask                       # [B,H,N,C,C]
    u = U - W @ P                                                       # corrected write values
    o = (q * g.exp()[..., None]) @ P + attn @ u
    return o.reshape(B, H, N * C, Dv)[:, :, :L].to(orig_dtype), S_final.to(orig_dtype)


def chunk_gated_delta_rule(q, k, v, beta, g, S=None, chunk_size=64):
    """
    Chunk-wise parallel (for training / prefill), numerically equivalent to the recurrent version.
    Shapes follow recurrent_gated_delta_rule; accepts bf16/fp16/fp32 (computed in fp32
    internally) and fp64 (computed in fp64 internally).
    """
    return _chunk_gated_delta_rule(q, k, v, beta, g, S, chunk_size)


def chunk_gated_delta_rule_triton(q, k, v, beta, g, S=None, chunk_size=64):
    """
    Historical entry point: same implementation as chunk_gated_delta_rule.

    The cross-chunk scan goes through the shared `codon.ops.scan.linear_recurrence_scan` (Triton scan kernel on CUDA,
    Hillis-Steele torch fallback otherwise), one to two orders of magnitude fewer kernel launches than the per-chunk python loop;
    the original Triton kernel was replaced because its cross-iteration `tl.dot` was reduced to tf32, degrading accuracy.
    """
    return _chunk_gated_delta_rule(q, k, v, beta, g, S, chunk_size)
