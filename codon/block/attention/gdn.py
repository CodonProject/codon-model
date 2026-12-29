import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel
import math
from codon.block.attention.base import BasicLinearAttention, depthwise_causal_conv
from codon.block.value_residual import ValueResidualGate
from codon.model.cache import GatedDeltaAttentionLayerCache
from codon.ops import AttentionOutput
from codon.ops.attn_cuda.gdn import (
    recurrent_gated_delta_rule,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_triton,
    HAS_TRITON as HAS_TRITON_GDN,
)


class GatedRMSNorm(BasicModel):
    '''Output normalisation gated by RMSNorm(x) * act(gate).

    activation semantics: 'silu' is the GDN default (fla's GatedDeltaNet uses silu);
    'sigmoid' is KDA (fla's KimiDeltaAttention uses sigmoid).
    '''
    def __init__(self, dim, eps=1e-6, activation='silu'):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, gate=None):
        dtype = x.dtype
        compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        xf = x.to(compute_dtype)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = (xf * self.weight.to(compute_dtype)).to(dtype)
        if gate is not None:
            out = out * (torch.sigmoid(gate) if self.activation == 'sigmoid' else F.silu(gate))
        return out


class GatedDeltaAttention(BasicLinearAttention):
    '''
    Gated DeltaNet attention (Mamba2 style delta rule + forget gate + write strength + output gate).

    The geometry differs from BasicLinearAttention: key/query head dim dk (default = head_dim),
    value head dim dv = dk * expand_v (enlarged), so it bypasses the parent's reshape_q/reshape_kv,
    rewrites forward entirely, and only inherits the type identity and the hidden_size/num_heads/head_dim fields.
    '''
    def __init__(self, hidden_size, num_heads, head_k_dim=None, expand_v=2.0,
                 conv_size=4, chunk_size=64, bias=False, dropout=0.0,
                 value_residual='none', value_residual_lambda=2.0,
                 value_residual_init=0.5, **kwargs):
        super().__init__(hidden_size=hidden_size, num_heads=num_heads,
                         num_kv_heads=num_heads, dropout=dropout, bias=bias, **kwargs)

        self.dk = head_k_dim or self.head_dim
        self.dv = int(self.dk * expand_v)
        self.conv_size = conv_size
        self.chunk_size = chunk_size
        dk_all = self.num_heads * self.dk
        dv_all = self.num_heads * self.dv

        # Override the projections the parent built from head_dim/kv_dim (geometry mismatch)
        self.q_proj = nn.Linear(hidden_size, dk_all, bias=bias)
        self.k_proj = nn.Linear(hidden_size, dk_all, bias=bias)
        self.v_proj = nn.Linear(hidden_size, dv_all, bias=bias)
        self.a_proj = nn.Linear(hidden_size, self.num_heads, bias=bias)   # forget gate alpha
        self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=bias)   # write strength beta
        self.g_proj = nn.Linear(hidden_size, dv_all, bias=bias)           # output gate
        self.o_proj = nn.Linear(dv_all, hidden_size, bias=bias)           # input is dv_all

        # depthwise short conv (padding handled manually to support the cache)
        self.q_conv = nn.Conv1d(dk_all, dk_all, conv_size, groups=dk_all, bias=False)
        self.k_conv = nn.Conv1d(dk_all, dk_all, conv_size, groups=dk_all, bias=False)
        self.v_conv = nn.Conv1d(dv_all, dv_all, conv_size, groups=dv_all, bias=False)

        # Mamba2-style parameterisation: alpha = exp(-A * softplus(a + dt_bias))
        A = torch.empty(self.num_heads).uniform_(1, 16)
        self.A_log = nn.Parameter(A.log())
        dt = torch.exp(torch.rand(self.num_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        self.o_norm = GatedRMSNorm(self.dv)

        # Value Residual (ResFormer, arXiv:2410.17897): V' = lambda1*V_1 + lambda2*V (the first layer of a family does not mix)
        self.v_res = (ValueResidualGate(value_residual, init=value_residual_init,
                                        constant=value_residual_lambda)
                      if value_residual != 'none' else None)

    @classmethod
    def cache_type(cls):
        return GatedDeltaAttentionLayerCache

    def _conv(self, x, conv, cache):
        return depthwise_causal_conv(x, conv, cache, self.conv_size)

    def forward(self, hidden_states, attention_mask=None, output_attentions=False,
                position_emb=None, embedding_start=0, embedding_pos=None,
                past_key_value=None, value_residual_state=None) -> AttentionOutput:
        B, L, _ = hidden_states.shape

        use_cache = past_key_value is not None
        if use_cache:
            if not isinstance(past_key_value, GatedDeltaAttentionLayerCache):
                raise TypeError(
                    f'GatedDeltaAttention requires GatedDeltaAttentionLayerCache, '
                    f'got {type(past_key_value).__name__}'
                )
            conv_cache = past_key_value.conv_state if past_key_value.conv_state is not None else (None, None, None)
            S0 = past_key_value.state
        else:
            conv_cache = (None, None, None)
            S0 = None

        q, cq = self._conv(self.q_proj(hidden_states), self.q_conv, conv_cache[0])
        k, ck = self._conv(self.k_proj(hidden_states), self.k_conv, conv_cache[1])
        v, cv = self._conv(self.v_proj(hidden_states), self.v_conv, conv_cache[2])

        q = q.view(B, L, self.num_heads, self.dk).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.dk).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.dv).transpose(1, 2)
        if self.v_res is not None:
            v = self.v_res(v, value_residual_state)
        q = F.normalize(q, dim=-1) * (self.dk ** -0.5)
        k = F.normalize(k, dim=-1)

        beta = torch.sigmoid(self.b_proj(hidden_states)).transpose(1, 2)
        g = -self.A_log.exp() * F.softplus(self.a_proj(hidden_states) + self.dt_bias)
        g = g.transpose(1, 2)

        compute_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        qf, kf, vf, bf, gf = (t.to(compute_dtype) for t in (q, k, v, beta, g))
        if L == 1:
            o, S = recurrent_gated_delta_rule(qf, kf, vf, bf, gf, S0)
        elif HAS_TRITON_GDN and self.dk in (32, 64, 128) and self.dv % 64 == 0:
            o, S = chunk_gated_delta_rule_triton(qf, kf, vf, bf, gf, S0, self.chunk_size)
        else:
            o, S = chunk_gated_delta_rule(qf, kf, vf, bf, gf, S0, self.chunk_size)

        o = o.to(hidden_states.dtype).transpose(1, 2)
        gate = self.g_proj(hidden_states).view(B, L, self.num_heads, self.dv)
        o = self.o_norm(o, gate).reshape(B, L, -1)
        output = self.o_proj(o)

        if use_cache:
            past_key_value.update(S, (cq, ck, cv), steps=L)
            return AttentionOutput(output=output, past_key_value=past_key_value)
        payload = {
            'state': S.detach(),
            'conv_state': tuple(c.detach() for c in (cq, ck, cv)),
        }
        return AttentionOutput(output=output, payload=payload)
