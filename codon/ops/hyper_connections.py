'''
From Hyper-Connections [arXiv:2409.19606]

A single hyper-connection (HC) expands "one residual stream" into n streams, using three matrices to define the strength of each connection endpoint inside a layer:

    H in R^{n x d}                             hyper hidden matrix (n residual streams)
    h_in = sum_s a_m[s] * H[s]                 width connection: input to the branch (paper A_m in R^{n x 1})
    H'[t] = sum_s a_r[s, t] * H[s]             width connection: mixing between streams (paper A_r in R^{n x n})
    H_new[t] = H'[t] + b[t] * T(h_in)          depth connection (paper B in R^{1 x n})

i.e. paper Eq.1-5: H_hat = B^T T(H^T A_m)^T + A_r^T H.

Initialisation (paper Eq.14, k = index of this connection within the layer):

    a_m = e_{k mod n},a_r = I_n,b = 1_n

so at initialisation a_m reads a single stream, a_r keeps every stream as is, and b = 1 -- exactly a Pre-Norm residual;
with n = 1 they are bit-identical (the default initialisation of lucidrains/hyper-connections).

The dynamic version (paper Eq.10-13) sends norm(H) through a zero-initialised linear layer + tanh, then multiplies by a small learnable initial value s:
because the linear layer starts at 0 and tanh(0) = 0, the dynamic term is exactly 0 at initialisation, and the input-dependent
connection strengths are only learned during training.

Layout convention: H keeps the stream first, [n, B, L, d] (no einops), while B/L/d match ordinary
hidden_states [B, L, d], so attention / cache never needs to know about the residual streams.
'''
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn


def expand_streams(x: torch.Tensor, num_streams: int) -> torch.Tensor:
    '''[B, L, d] -> [n, B, L, d]: the network entry copies H^0 n times (paper section 2.1).'''
    if num_streams < 1:
        raise ValueError(f'num_streams must be >= 1, got {num_streams}')
    if num_streams == 1:
        return x.unsqueeze(0)
    return x.unsqueeze(0).expand(num_streams, *x.shape)


def reduce_streams(streams: torch.Tensor) -> torch.Tensor:
    '''[n, B, L, d] -> [B, L, d]: the exit sums over rows (last paragraph of paper section 2.1), then goes through the final norm.'''
    return streams.sum(dim=0)


def init_static_alpha(num_streams: int, layer_index: int = 0) -> torch.Tensor:
    '''Static [A_m | A_r] of paper Eq.14: shape [n, n+1], column 0 is a_m and the rest is a_r = I_n.'''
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
    Width connection + depth connection weights.

    Args:
        streams: [n, B, L, d], the current hyper hidden matrix.
        normed: [n, B, L, d], norm(streams), only used to predict the dynamic parameters.
        static_alpha: [n, n+1], column 0 is a_m, columns 1..n are a_r.
        dynamic_alpha_fn: [d, n+1], zero-initialised; None means a purely static HC.
        dynamic_alpha_scale: scalar, scale of the dynamic term.
        tanh: whether the dynamic term goes through tanh (the paper default).
        static_beta: [n], depth connection weights, initialised to 1 as in the paper.
        dynamic_beta_fn: [d], zero-initialised; None means beta is purely static.
        dynamic_beta_scale: scalar.

    Returns:
        (branch_input [B, L, d], residual_streams [n, B, L, d], beta [n, 1, 1, 1] or None)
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
        # [n, 1, 1, 1]: can be broadcast directly against the [1, B, L, d] branch output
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
    '''Depth connection: H_new[t] = H'[t] + b[t] * T(h_in), adding the branch output back stream by stream.'''
    return residual_streams + beta * branch_output.unsqueeze(0)
