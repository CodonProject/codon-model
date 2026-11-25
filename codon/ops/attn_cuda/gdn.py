'''
Gated DeltaNet 算子集。

三个实现，数值等价（float32 下 err < 1e-6）：
  - recurrent_gated_delta_rule：逐 token 递推（decode）
  - chunk_gated_delta_rule：chunk-wise 并行（训练 / prefill，纯 torch）
  - chunk_gated_delta_rule_triton：同一实现的历史入口（见下）

跨块状态递推 S_{i+1} = A_tilde_i @ S_i + B_tilde_i 是一阶线性递归（序列依赖）。
旧版用 python for 循环逐块推进，每块要发 4~5 个 kernel；本机（Windows/WDDM）
单次 kernel launch ≈ 320 us，L=2048 时仅这一圈循环就要 70 ms。现在改成
`linalg.linear_recurrence_scan` 的并行前缀 scan（log2(N) 轮批量 matmul），
整个 chunk 算子在 L=512 上从 27.8 ms 降到 ~5 ms。

`chunk_gated_delta_rule_triton` 不再单独实现：早先的 Triton kernel 把跨迭代
`tl.dot` 的累加变量降到 tf32，精度退化（见 git 历史里的 _s_scan 注释），
而纯 torch 的并行 scan 已经把这一步的 kernel 数压到很少，所以两者共用一条路径。
保留这个名字只是为了让既有 import 继续可用。
'''
import torch
import torch.nn.functional as F

from .linalg import linear_recurrence_scan, solve_unit_lower

try:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


# ============================================================
# 逐 token 递推（解码用）
# ============================================================
def recurrent_gated_delta_rule(q, k, v, beta, g, S=None):
    """
    逐 token 递推（解码用）。
    q,k: (B,H,L,Dk)  v: (B,H,L,Dv)  beta,g: (B,H,L)  g = log(alpha) <= 0
    S: (B,H,Dk,Dv)
    """
    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    if S is None:
        S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for t in range(L):
        S = S * g[:, :, t].exp()[..., None, None]                       # 遗忘
        kt, vt = k[:, :, t], v[:, :, t]
        bt = beta[:, :, t, None]
        v_old = (kt.unsqueeze(-2) @ S).squeeze(-2)                      # 读出旧值 k^T S
        delta = bt * (vt - v_old)                                       # delta rule
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((q[:, :, t].unsqueeze(-2) @ S).squeeze(-2))
    return torch.stack(outs, dim=2), S


# ============================================================
# Chunk-wise 并行（训练 / prefill 用）
# ============================================================
def _chunk_gated_delta_rule(q, k, v, beta, g, S=None, chunk_size=64):
    '''chunk 版的公共实现（fp32 计算，输出回落输入 dtype）。'''
    orig_dtype = q.dtype
    if orig_dtype != torch.float32:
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
    g = g.reshape(B, H, N, C).cumsum(-1)                                # 块内累计 log-decay γ

    dev = q.device
    tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev))
    strict_tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev), diagonal=-1)
    eye_c = torch.eye(C, device=dev)
    eye_k = torch.eye(Dk, device=dev)

    # D_ij = exp(γ_i - γ_j) (i>=j)，上三角为 0；[B,H,N,C,C] 很小，一次算完
    decay_mask = (g[..., :, None] - g[..., None, :]).masked_fill(~tril, float("-inf")).exp()

    # ---- 块内 WY：一次三角求解同时解出 W / U ----
    # A 严格下三角（nilpotent），M = I - A 单位下三角；右端按通道拼接后一次解出
    A = -(k_beta @ k.transpose(-1, -2)) * decay_mask
    A = A.masked_fill(~strict_tril, 0.0)
    M = eye_c - A
    rhs = torch.cat([k_beta * g.exp()[..., None], v_beta], dim=-1)      # [B,H,N,C,Dk+Dv]
    WU = solve_unit_lower(M, rhs)
    W, U = WU[..., :Dk], WU[..., Dk:]

    # ---- 跨块递推 S_{i+1} = A_tilde_i S_i + B_tilde_i ----
    if S is None:
        S = q.new_zeros(B, H, Dk, Dv)
    Mmat = k * (g[..., -1:] - g).exp()[..., None]                       # K→ = exp(γ_L-γ)⊙k
    Mmat_t = Mmat.transpose(-1, -2)                                     # [B,H,N,Dk,C]
    decay_last = g[..., -1].exp()                                       # [B,H,N]
    A_tilde = decay_last[..., None, None] * eye_k - Mmat_t @ W
    B_tilde = Mmat_t @ U
    P, S_final = linear_recurrence_scan(A_tilde, B_tilde, S)            # P: [B,H,N,Dk,Dv]

    # ---- 输出 ----
    attn = (q @ k.transpose(-1, -2)) * decay_mask                       # [B,H,N,C,C]
    u = U - W @ P                                                       # 校正后的写入值
    o = (q * g.exp()[..., None]) @ P + attn @ u
    return o.reshape(B, H, N * C, Dv)[:, :, :L].to(orig_dtype), S_final.to(orig_dtype)


def chunk_gated_delta_rule(q, k, v, beta, g, S=None, chunk_size=64):
    """
    Chunk-wise 并行（训练 / prefill 用），与递推版本数值等价。
    形状同 recurrent_gated_delta_rule；接受 bf16/fp16 输入（内部 fp32 计算）。
    """
    return _chunk_gated_delta_rule(q, k, v, beta, g, S, chunk_size)


def chunk_gated_delta_rule_triton(q, k, v, beta, g, S=None, chunk_size=64):
    """
    历史入口：与 chunk_gated_delta_rule 同一实现。

    跨块 scan 已改成纯 torch 的并行前缀 scan（log2(N) 轮批量 matmul），比
    逐块 python 循环少一到两个数量级的 kernel launch；原 Triton kernel 因
    跨迭代 `tl.dot` 被降为 tf32、精度退化，已移除。
    """
    return _chunk_gated_delta_rule(q, k, v, beta, g, S, chunk_size)
