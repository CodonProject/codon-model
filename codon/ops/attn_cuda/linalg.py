'''
Small linear-algebra utilities: unit-lower-triangular solve + parallel prefix scan for first-order linear recurrences.

Both functions are the shared substrate of the KDA / GDN chunk implementations, and their motivation is the same observation:

    in operators like these ("small tensors, many kernels") the **number of kernel launches** costs more than the FLOPs.
    On this machine (RTX 5070 Laptop, Windows/WDDM) one launch is ~320 us, so
    "a python loop per chunk / per column" turns an operator that should take 10 ms into hundreds of ms.

Hence:
  - `linear_recurrence_scan` uses a Hillis-Steele parallel prefix scan to squeeze the
    N-step python loop across chunks into log2(N) rounds of batched matmul;
  - `solve_unit_lower` always performs the triangular solve in float32 (CUDA's
    `triangular_solve_cuda` has no bf16 support, and `torch.linalg.inv` does not support low precision either),
    while keeping the input dtype on the outside.
'''
import torch


# ============================================================
# Unit lower-triangular solve
# ============================================================
def _solve_unit_lower_doubling(L, R):
    '''Pure-multiplication unit lower-triangular solve (fallback path with no C library dependency).

    Uses the doubling partial sum of (I + N)^{-1} = sum_k (-N)^k:
        P_{2m} = (I + (-N)^m) P_m,  (-N)^{2m} = ((-N)^m)^2
    for nilpotent N (strictly lower-triangular, N^C = 0) only log2(C) rounds are needed, and the whole thing is differentiable.
    '''
    C = L.shape[-1]
    eye = torch.eye(C, device=L.device, dtype=L.dtype)
    N = eye - L                                  # strictly lower-triangular, nilpotent
    P = eye.expand_as(L).clone()
    S = -N
    m = 1
    while m < C:
        P = P + S @ P
        S = S @ S
        m *= 2
    return P @ R


def solve_unit_lower(L, R):
    '''
    Solves `L X = R`, where `L` is a batched unit lower-triangular matrix (ones on the diagonal).

    Args:
        L: (..., C, C) unit lower-triangular.
        R: (..., C, K) right-hand side.

    Returns:
        X: (..., C, K), same dtype as `R`.

    Implementation: everything is promoted to float32 and solved with `torch.linalg.solve_triangular` (bf16/fp16
    are not implemented on CUDA, while fp32 has the BLAS `trsm`); any exception falls back to the pure-multiplication
    path of `_solve_unit_lower_doubling`, so it also runs on CPU / MPS / old drivers.
    '''
    out_dtype = R.dtype
    L32 = L.float()
    R32 = R.float()
    try:
        X = torch.linalg.solve_triangular(L32, R32, upper=False, unitriangular=True)
    except (NotImplementedError, RuntimeError):
        X = _solve_unit_lower_doubling(L32, R32)
    return X.to(out_dtype)


# ============================================================
# Parallel prefix scan for first-order linear recurrences
# ============================================================
def linear_recurrence_scan(A, B, S0=None):
    '''
    Solves the first-order linear recurrence `S_{i+1} = A_i @ S_i + B_i` (i = 0..N-1).

    This is the cross-chunk state recurrence of the chunk-wise delta rule: originally an N-step python loop,
    replaced here by a Hillis-Steele prefix scan of log2(N) rounds of batched matmul.

    Args:
        A: (..., N, Dk, Dk) state transition matrix of every chunk.
        B: (..., N, Dk, Dv) input term of every chunk.
        S0: (..., Dk, Dv) initial state; None is treated as 0.

    Returns:
        P: (..., N, Dk, Dv), `P[..., i] = S_i` (entry state of the i-th chunk);
        S_final: (..., Dk, Dv), the state after the last chunk.

    Composition rule: two adjacent transforms (A1,B1) applied after (A0,B0) give
        (A1 @ A0, A1 @ B0 + B1)
    after the inclusive scan `(A_i, B_i)` covers chunks 0..i, hence `S_{i+1} = A_i S_0 + B_i`.
    '''
    if A.shape[-3] == 0:
        Dk, Dv = A.shape[-2], B.shape[-1]
        S = A.new_zeros(A.shape[:-3] + (Dk, Dv)) if S0 is None else S0
        return S.new_empty(A.shape[:-3] + (0, Dk, Dv)), S

    N = A.shape[-3]
    Dk, Dv = A.shape[-2], B.shape[-1]
    A32 = A.float()
    B32 = B.float()
    S0 = A32.new_zeros(A32.shape[:-3] + (Dk, Dv)) if S0 is None else S0.float()

    Aa, Bb = A32, B32
    step = 1
    while step < N:
        A_tail = Aa[..., step:, :, :]
        B_tail = Bb[..., step:, :, :]
        A_head = Aa[..., :-step, :, :]
        B_head = Bb[..., :-step, :, :]
        new_A = A_tail @ A_head
        new_B = A_tail @ B_head + B_tail
        Aa = torch.cat([Aa[..., :step, :, :], new_A], dim=-3)
        Bb = torch.cat([Bb[..., :step, :, :], new_B], dim=-3)
        step *= 2

    states = Aa @ S0.unsqueeze(-3) + Bb          # (..., N, Dk, Dv): S_{i+1}
    P = torch.cat([S0.unsqueeze(-3), states[..., :-1, :, :]], dim=-3)
    return P.to(A.dtype), states[..., -1, :, :].to(A.dtype)
