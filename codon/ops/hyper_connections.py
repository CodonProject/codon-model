'''
From Hyper-Connections [arXiv:2409.19606]

一条超级连接（HC）把「一条残差流」扩成 n 条，用三个矩阵定义一层内部各连接端的强度：

    H ∈ R^{n×d}                               超隐藏矩阵（n 条残差流）
    h_in = Σ_s a_m[s] · H[s]                  宽度连接：进分支的输入（论文 A_m ∈ R^{n×1}）
    H'[t] = Σ_s a_r[s, t] · H[s]              宽度连接：流间混合（论文 A_r ∈ R^{n×n}）
    H_new[t] = H'[t] + b[t] · T(h_in)         深度连接（论文 B ∈ R^{1×n}）

即论文 Eq.1-5：Ĥ = B^T T(H^T A_m)^T + A_r^T H。

初始化（论文 Eq.14，k = 该连接在层内的序号）：

    a_m = e_{k mod n}，a_r = I_n，b = 1_n

于是初始化时 a_m 只读一条流、a_r 原样保留各流、b = 1 —— 严格等价于 Pre-Norm 残差；
n = 1 时更是逐位相同（lucidrains/hyper-connections 的默认初始化）。

动态版本（论文 Eq.10-13）用 norm(H) 过零初始化线性层 + tanh、再乘一个小的可学初值 s：
因为线性层初始为 0，tanh(0)=0，所以初始化时动态项严格为 0，训练中才逐步学到
与输入相关的连接强度。

布局约定：H 用「流在最前」的 [n, B, L, d]（不引入 einops），B/L/d 与普通
hidden_states [B, L, d] 一致，因此 attention / cache 全部无需感知残差流。
'''
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn


def expand_streams(x: torch.Tensor, num_streams: int) -> torch.Tensor:
    '''[B, L, d] -> [n, B, L, d]：网络入口把 H^0 复制 n 份（论文 §2.1）。'''
    if num_streams < 1:
        raise ValueError(f'num_streams must be >= 1, got {num_streams}')
    if num_streams == 1:
        return x.unsqueeze(0)
    return x.unsqueeze(0).expand(num_streams, *x.shape)


def reduce_streams(streams: torch.Tensor) -> torch.Tensor:
    '''[n, B, L, d] -> [B, L, d]：出口按行求和（论文 §2.1 末段），再进 final norm。'''
    return streams.sum(dim=0)


def init_static_alpha(num_streams: int, layer_index: int = 0) -> torch.Tensor:
    '''论文 Eq.14 的静态 [A_m | A_r]：形状 [n, n+1]，第 0 列是 a_m，其余是 a_r = I_n。'''
    if num_streams < 1:
        raise ValueError(f'num_streams must be >= 1, got {num_streams}')
    alpha = torch.zeros(num_streams, num_streams + 1)
    alpha[layer_index % num_streams, 0] = 1.0
    alpha[:, 1:] = torch.eye(num_streams)
    return alpha


def hyper_width_connection(
    streams: torch.Tensor,
    normed: torch.Tensor,
    static_alpha: torch.Tensor,
    dynamic_alpha_fn: Optional[torch.Tensor] = None,
    dynamic_alpha_scale: Optional[torch.Tensor] = None,
    tanh: bool = True,
    static_beta: Optional[torch.Tensor] = None,
    dynamic_beta_fn: Optional[torch.Tensor] = None,
    dynamic_beta_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    '''
    宽度连接 + 深度连接权重。

    Args:
        streams: [n, B, L, d]，当前超隐藏矩阵。
        normed: [n, B, L, d]，norm(streams)，只用来预测动态参数。
        static_alpha: [n, n+1]，第 0 列 a_m，第 1..n 列 a_r。
        dynamic_alpha_fn: [d, n+1]，零初始化；None 表示纯静态 HC。
        dynamic_alpha_scale: 标量，动态项缩放。
        tanh: 动态项是否过 tanh（论文默认）。
        static_beta: [n]，深度连接权重，论文初始化为 1。
        dynamic_beta_fn: [d]，零初始化；None 表示 β 纯静态。
        dynamic_beta_scale: 标量。

    Returns:
        (branch_input [B, L, d], residual_streams [n, B, L, d], beta [n, 1, 1, 1] 或 None)
    '''
    num_streams = streams.shape[0]
    dtype = normed.dtype

    alpha = static_alpha.to(dtype).reshape(num_streams, 1, 1, num_streams + 1)
    if dynamic_alpha_fn is not None:
        dynamic = normed @ dynamic_alpha_fn.to(dtype)          # [n, B, L, n+1]
        if tanh:
            dynamic = torch.tanh(dynamic)
        alpha = alpha + dynamic * dynamic_alpha_scale.to(dtype)

    a_m = alpha[..., 0]                                        # [n, B, L]
    a_r = alpha[..., 1:]                                       # [n, B, L, n]

    branch_input = torch.einsum('sbld,sbl->bld', streams, a_m)
    residual_streams = torch.einsum('sbld,sblt->tbld', streams, a_r)

    beta = None
    if static_beta is not None:
        # [n, 1, 1, 1]：可直接与 [1, B, L, d] 的分支输出广播相乘
        beta = static_beta.to(dtype).reshape(num_streams, 1, 1, 1)
        if dynamic_beta_fn is not None:
            dynamic = normed @ dynamic_beta_fn.to(dtype)       # [n, B, L]
            if tanh:
                dynamic = torch.tanh(dynamic)
            beta = beta + (dynamic * dynamic_beta_scale.to(dtype)).unsqueeze(-1)

    return branch_input, residual_streams, beta


def hyper_depth_connection(
    residual_streams: torch.Tensor,
    branch_output: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    '''深度连接：H_new[t] = H'[t] + b[t] · T(h_in)，逐流加回分支输出。'''
    return residual_streams + beta * branch_output.unsqueeze(0)
