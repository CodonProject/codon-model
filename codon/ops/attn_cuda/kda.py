'''
Kimi Delta Attention (KDA) 算子集。

KDA 就是把 Gated DeltaNet 的「每头标量遗忘门」换成「每通道对角遗忘门」：

    S_t = (I - β_t k_t k_tᵀ) Diag(α_t) S_{t-1} + β_t k_t v_tᵀ
    o_t = q_tᵀ S_t

α_t ∈ R^{Dk}（逐通道），g_t = log α_t ≤ 0；GDN 是 α_t 为标量（各通道相同）的特例。

两个实现，数值等价（fp32 下 err < 1e-5，前提是 q/k 已 L2 归一化：
WY 前向替换的良态性与 GDN 一样依赖 |k_c·k_j| <= 1，block 调用前已做 F.normalize）：
  - recurrent_kimi_delta_rule：逐 token 递推（decode / L == 1）
  - chunk_kimi_delta_rule：chunk-wise 并行（训练 / prefill，纯 torch）

chunk 版的结构与 gdn.py 完全一致（WY 表示 + 三角求解 + 跨块在线 scan），区别只在
C×C 的块内衰减核：
  - GDN 的 exp(γ_c - γ_j) 是标量，可直接广播成 [.., C, C]；
  - KDA 的 exp(γ_c - γ_j) 逐通道，若拆成 exp(γ_c)·exp(-γ_j) 再相乘，
    γ 累加后可达 -1e2 量级，exp(-γ_j) 会直接溢出成 inf。

所以块内核对 KDA 用「按 2 的幂二分」而不是整块分解：下三角的任意元素 (c, j), c > j，
取 s = 2^k 为 c、j 第一个不同的二进制位，则 c 落在某个 2s 对齐块的下半、j 落在同块的
上半；用列块末行的 γ 当参考点 r，把 exp(γ_c - γ_j) 拆成 exp(γ_c - r)·exp(r - γ_j)。
γ 沿 token 轴单调不增，所以 c 在列块之后时 γ_c ≤ r、j 在列块内时 γ_j ≥ r，两个因子
都 ≤ 1 —— 既不溢出，也不需要 clamp，且乘积精确。s = 1, 2, 4, ..., C/2 恰好把下三角的
每个元素覆盖一次，整个 C×C 衰减核都是 batched matmul，对角项 q_c·k_c 单独补上。

性能要点（本机实测：单次 kernel launch ≈ 320 us，Windows/WDDM）：
  1. 旧的「逐列 64 次循环 + 逐 chunk python 循环」版本一次前向要发几百次 kernel，
     L=2048 时 324 ms；现在块内核二分 matmul、跨块状态递推交给
    `linalg.linear_recurrence_scan`（log2(N) 轮批量 matmul），同一形状降到 ~5 ms。
  2. 三角求解统一走 `linalg.solve_unit_lower`：内部升 fp32（CUDA 上
     `triangular_solve_cuda` 不支持 bf16），因此本算子现在**接受 bf16 输入**
     （内部 fp32 计算、输出回落原 dtype）。
  3. `chunk_size=None` 时按序列长度自动选（≤ 768 用 64，≥ 3072 用 256，其余 128）；
     短序列是 launch 受限、长序列是块数受限，自动档在实测表里都取到最优点附近。
'''
import functools

import torch
import torch.nn.functional as F

from .linalg import linear_recurrence_scan, solve_unit_lower


def _disable_autocast(fn):
    '''让算子内部始终按显式 dtype（fp32）计算。

    外层若有 `torch.autocast('cuda', bf16)`（训练脚本的常规做法），算子里的 `@`
    属于 autocast 白名单，会被降到 bf16 并返回 bf16，与显式 fp32 的中间态
    （`attn = q.new_zeros(...)`、`torch.eye(...)`）冲突——表现为
    `Index put requires the source and destination dtypes match`。
    '''

    @functools.wraps(fn)
    def wrapper(q, k, v, beta, g, *args, **kwargs):
        with torch.autocast(device_type=q.device.type, enabled=False):
            return fn(q, k, v, beta, g, *args, **kwargs)

    return wrapper


# 自动 chunk_size 的分档阈值（见 `_auto_chunk_size`）
_AUTO_CHUNK_SMALL = 64
_AUTO_CHUNK_MID = 128
_AUTO_CHUNK_LARGE = 256


def _auto_chunk_size(L: int) -> int:
    '''按序列长度挑 chunk_size（本机实测的最优档，见 docs/block/kda.md 的表）。'''
    if L <= 768:
        return _AUTO_CHUNK_SMALL
    if L >= 3072:
        return _AUTO_CHUNK_LARGE
    return _AUTO_CHUNK_MID


# ============================================================
# 逐 token 递推（解码用）
# ============================================================
@_disable_autocast
def recurrent_kimi_delta_rule(q, k, v, beta, g, S=None):
    '''
    逐 token 递推（解码用）。

    Args:
        q, k: (B, H, L, Dk)
        v: (B, H, L, Dv)
        beta: (B, H, L) 写入强度
        g: (B, H, L, Dk) 逐通道 log 衰减，g = log(alpha) <= 0
        S: (B, H, Dk, Dv) 初始状态，None 视为全零

    Returns:
        o: (B, H, L, Dv), S: (B, H, Dk, Dv)
    '''
    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    if S is None:
        S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for t in range(L):
        S = S * g[:, :, t].exp()[..., None]                    # 逐通道遗忘
        kt, vt = k[:, :, t], v[:, :, t]
        bt = beta[:, :, t, None]
        v_old = (kt.unsqueeze(-2) @ S).squeeze(-2)             # 读出旧值 k^T S
        delta = bt * (vt - v_old)                              # delta rule
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((q[:, :, t].unsqueeze(-2) @ S).squeeze(-2))
    return torch.stack(outs, dim=2), S


# ============================================================
# Chunk-wise 并行（训练 / prefill 用）
# ============================================================
@_disable_autocast
def chunk_kimi_delta_rule(q, k, v, beta, g, S=None, chunk_size=None, tile_size=None):
    '''
    Chunk-wise 并行（训练 / prefill 用），与递推版本数值等价。

    形状同 recurrent_kimi_delta_rule；g 为 (B, H, L, Dk) 的逐通道 log 衰减。
    推导见 KDA 论文（arXiv:2510.26692）附录 C 伪代码：令 ǩ = exp(γ)⊙k、
    k̂ = exp(-γ)⊙k，块内解 (I + M)W = β⊙ǩ、(I + M)U = β⊙v，
    其中 M[c, j] = β_c (ǩ_c·k̂_j)（严格下三角），再逐块：
        z = U - W S,  o = q̂ S + A z,  S ← exp(γ_L)⊙S + K→ᵀ z

    实现上：
      - 块内核（attn / coll）按 2 的幂二分：对 c > j，取 s = 2^k（c、j 首个不同的
        二进制位）与参考点 r = γ[列块末行]，把 exp(γ_c - γ_j) 拆成
            exp(γ_c - r)·exp(r - γ_j)
        γ 沿序列单调不增，两个因子都 ≤ 1，既不需要 clamp 也不会溢出；下三角被
        s = 1, 2, ..., C/2 各覆盖一次，全程 batched matmul（对角项 q_c·k_c 单独补）；
      - W/U 一次 `solve_unit_lower` 联立解出（右端按通道拼接）；
      - 跨块递推 `S_{i+1} = A_tilde_i S_i + B_tilde_i` 交给并行前缀 scan。

    Args:
        chunk_size: None 表示按 L 自动选（64 / 128 / 256，见 `_auto_chunk_size`）。
        tile_size: 旧版两级 tile 的宽度，现已不再使用（保留参数兼容旧调用）。
    '''
    orig_dtype = q.dtype
    if orig_dtype != torch.float32:
        q, k, v, beta, g = (t.float() for t in (q, k, v, beta, g))
        S = None if S is None else S.float()

    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    C = _auto_chunk_size(L) if chunk_size is None else int(chunk_size)
    pad = (C - L % C) % C
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        beta = F.pad(beta, (0, pad))
        g = F.pad(g, (0, 0, 0, pad))                          # [B,H,L,Dk]，pad 序列轴
    N = (L + pad) // C

    q = q.reshape(B, H, N, C, Dk)
    k = k.reshape(B, H, N, C, Dk)
    v = v.reshape(B, H, N, C, Dv)
    beta = beta.reshape(B, H, N, C)
    g = g.reshape(B, H, N, C, Dk).cumsum(-2)                   # 块内累计 log-decay γ

    dev = q.device
    eye_c = torch.eye(C, device=dev)
    eye_k = torch.eye(Dk, device=dev)

    g_last = g[..., -1:, :]                                   # [B,H,N,1,Dk]
    q_act = q * g.exp()                                       # q̂ = exp(γ)⊙q
    k_act = k * g.exp()                                       # ǩ = exp(γ)⊙k
    k_fwd = k * (g_last - g).exp()                            # K→ = exp(γ_L-γ)⊙k

    # ---- 块内 C×C 衰减核：按 2 的幂二分，全程 matmul ---- #
    # A[c, j] = Σ_d q_c·exp(γ_c - γ_j)·k_j（c >= j，含对角），
    # coll 同形但行因子换成 k_c、只要严格下三角。
    # 对任意 c > j，令 s = 2^k 是 c、j 第一个不同的二进制位，则 c 落在某个 2s 对齐
    # 块的下半、j 落在同块的上半，于是取参考点 r = γ[列块最后一行]：
    #     exp(γ_c - γ_j) = exp(γ_c - r)·exp(r - γ_j)
    # γ 沿 token 单调不增 ⇒ c 在列块之后时 γ_c ≤ r、j 在列块内时 γ_j ≥ r，
    # 两个因子都 ≤ 1，不需要 clamp、不会溢出，且乘积精确。
    # s = 1, 2, 4, ..., C/2 恰好覆盖下三角的每个元素一次，没有逐元素大核。
    attn = q.new_zeros(B, H, N, C, C)
    coll = q.new_zeros(B, H, N, C, C)
    s = 1
    while s < C:
        m = C // (2 * s)
        q_blocks = q.view(B, H, N, C // s, s, Dk)
        k_blocks = k.view(B, H, N, C // s, s, Dk)
        g_blocks = g.view(B, H, N, C // s, s, Dk)
        q_row = q_blocks[:, :, :, 1::2]                        # 下半块 [B,H,N,m,s,Dk]
        k_row = k_blocks[:, :, :, 1::2]
        g_row = g_blocks[:, :, :, 1::2]
        k_col = k_blocks[:, :, :, 0::2]                        # 上半块
        g_col = g_blocks[:, :, :, 0::2]
        r = g_col[..., -1:, :]                                 # 列块末行 γ
        dr = (g_row - r).exp()                                 # ≤ 1
        dc = (r - g_col).exp()                                 # ≤ 1
        k_col_t = (k_col * dc).transpose(-1, -2)               # [B,H,N,m,Dk,s]
        # 行块 = 奇数编号（下半）、列块 = 同一下标的偶数编号（上半），成对写入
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

    # 对角项 A[c, c] = q_c·k_c（coll 对角保持 0）
    diag_qk = (q * k).sum(-1)                                  # [B,H,N,C]
    attn = attn + torch.diag_embed(diag_qk)

    M = coll * beta.unsqueeze(-1)                             # 行乘 β_c
    Lm = M + eye_c
    rhs = torch.cat([beta.unsqueeze(-1) * k_act, beta.unsqueeze(-1) * v], dim=-1)
    WU = solve_unit_lower(Lm, rhs)
    W = WU[..., :Dk]
    U = WU[..., Dk:]
    del coll, M, Lm, rhs, WU

    # 跨块递推 S_{i+1} = A_tilde_i S_i + B_tilde_i
    k_fwd_t = k_fwd.transpose(-1, -2)                          # [B,H,N,Dk,C]
    decay_last = g_last.exp().squeeze(-2)                      # [B,H,N,Dk]
    A_tilde = decay_last[..., :, None] * eye_k - k_fwd_t @ W   # diag(exp(γ_L)) - K→ᵀW
    B_tilde = k_fwd_t @ U                                      # K→ᵀU
    P, S_final = linear_recurrence_scan(A_tilde, B_tilde, S)   # P: [B,H,N,Dk,Dv]

    z = U - W @ P                                              # 校正后的写入值
    o = q_act @ P + attn @ z                                   # q̂ S + A z
    o = o.reshape(B, H, N * C, Dv)[:, :, :L]
    return o.to(orig_dtype), S_final.to(orig_dtype)
