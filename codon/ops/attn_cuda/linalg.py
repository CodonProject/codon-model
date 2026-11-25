'''
线性代数小工具：unit-lower-triangular 求解 + 一阶线性递推的并行前缀 scan。

这两个函数是 KDA / GDN chunk 实现的共用底片，动机都来自同一个观测：

    在这类「小张量、多 kernel」的算子里，**kernel 启动次数**比 FLOPs 更贵。
    本机（RTX 5070 Laptop, Windows/WDDM）单次 launch ≈ 320 us，所以
    「逐 chunk / 逐列的 python 循环」会把一个本该 10 ms 的算子拖到几百 ms。

因此：
  - `linear_recurrence_scan` 用 Hillis-Steele 并行前缀 scan 把跨 chunk 的
    N 步 python 循环压成 log2(N) 轮批量 matmul；
  - `solve_unit_lower` 统一在 float32 下做三角求解（CUDA 的
    `triangular_solve_cuda` 不支持 bf16，`torch.linalg.inv` 也不支持低精度），
    对外保持输入的 dtype。
'''
import torch


# ============================================================
# 单位下三角求解
# ============================================================
def _solve_unit_lower_doubling(L, R):
    '''纯乘法实现的单位下三角求解（无 C 库依赖的兜底路径）。

    用 (I + N)^{-1} = Σ_k (-N)^k 的倍增部分和：
        P_{2m} = (I + (-N)^m) P_m,  (-N)^{2m} = ((-N)^m)^2
    对 nilpotent 的 N（严格下三角，N^C = 0）只需 log2(C) 轮，完全可微。
    '''
    C = L.shape[-1]
    eye = torch.eye(C, device=L.device, dtype=L.dtype)
    N = eye - L                                  # 严格下三角、nilpotent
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
    解 `L X = R`，其中 `L` 是批量单位下三角（对角为 1）。

    Args:
        L: (..., C, C) 单位下三角。
        R: (..., C, K) 右端项。

    Returns:
        X: (..., C, K)，dtype 与 `R` 一致。

    实现：统一升到 float32 走 `torch.linalg.solve_triangular`（CUDA 上 bf16/fp16
    未实现，fp32 有 BLAS `trsm`）；任何异常都退回 `_solve_unit_lower_doubling`
    纯乘法路径，保证在 CPU / MPS / 老驱动上也能跑。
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
# 一阶线性递推的并行前缀 scan
# ============================================================
def linear_recurrence_scan(A, B, S0=None):
    '''
    解一阶线性递推 `S_{i+1} = A_i @ S_i + B_i`（i = 0..N-1）。

    这是 chunk-wise delta rule 的跨块状态递推：本来是一个 N 步 python 循环，
    这里用 Hillis-Steele 前缀 scan 换成 log2(N) 轮批量 matmul。

    Args:
        A: (..., N, Dk, Dk) 每个 chunk 的状态转移矩阵。
        B: (..., N, Dk, Dv) 每个 chunk 的输入项。
        S0: (..., Dk, Dv) 初始状态，None 视为 0。

    Returns:
        P: (..., N, Dk, Dv)，`P[..., i] = S_i`（第 i 个 chunk 的入口状态）；
        S_final: (..., Dk, Dv)，最后一个 chunk 之后的状态。

    组合律：两个相邻变换 (A1,B1) 作用在 (A0,B0) 之后为
        (A1 @ A0, A1 @ B0 + B1)
    inclusive scan 结束后 `(A_i, B_i)` 覆盖 chunk 0..i，故 `S_{i+1} = A_i S_0 + B_i`。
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
