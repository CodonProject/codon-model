'''
Small linear-algebra utilities for the KDA / GDN chunk implementations: unit-lower-triangular solve.

The cross-chunk recurrence `linear_recurrence_scan` lives in `codon.ops.scan` and is imported from there
directly by the chunk implementations (`gdn.py` / `kda.py`).

In operators like these ("small tensors, many kernels") the **number of kernel launches** costs more than the FLOPs.
On this machine (RTX 5070 Laptop, Windows/WDDM) one launch is ~320 us, so
"a python loop per chunk / per column" turns an operator that should take 10 ms into hundreds of ms.

`solve_unit_lower` performs the triangular solve in float32 for fp16/bf16/fp32
inputs (CUDA's `triangular_solve_cuda` has no bf16 support, and `torch.linalg.inv`
does not support low precision either) and in float64 for fp64 inputs, while
keeping the input dtype on the outside.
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
    N = L - eye                                  # strictly lower-triangular, nilpotent
    # Apply the partial sum directly to R, skipping a final unused square.
    result = R
    S = -N
    m = 1
    while m < C:
        result = result + S @ result
        m *= 2
        if m < C:
            S = S @ S
    return result


def solve_unit_lower(L, R):
    '''
    Solves `L X = R`, where `L` is a batched unit lower-triangular matrix (ones on the diagonal).

    Args:
        L: (..., C, C) unit lower-triangular.
        R: (..., C, K) right-hand side.

    Returns:
        X: (..., C, K), same dtype as `R`.

    Implementation: everything is promoted to float32 (float64 for fp64 inputs) and solved with
    `torch.linalg.solve_triangular` (bf16/fp16 are not implemented on CUDA, while fp32 has the
    BLAS `trsm`); any exception falls back to the pure-multiplication path of
    `_solve_unit_lower_doubling`, so it also runs on CPU / MPS / old drivers.
    '''
    out_dtype = R.dtype
    compute_dtype = torch.float64 if (L.dtype == torch.float64 or R.dtype == torch.float64) else torch.float32
    Lc = L.to(compute_dtype)
    Rc = R.to(compute_dtype)
    try:
        X = torch.linalg.solve_triangular(Lc, Rc, upper=False, unitriangular=True)
    except (NotImplementedError, RuntimeError):
        X = _solve_unit_lower_doubling(Lc, Rc)
    return X.to(out_dtype)
