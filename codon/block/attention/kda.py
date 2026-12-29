import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from codon.block.attention.base import BasicLinearAttention, depthwise_causal_conv
from codon.block.attention.gdn import GatedRMSNorm
from codon.block.value_residual import ValueResidualGate
from codon.model.cache import KimiDeltaAttentionLayerCache
from codon.ops import AttentionOutput
from codon.ops.attn_cuda.kda import (
    recurrent_kimi_delta_rule,
    chunk_kimi_delta_rule,
)


class KimiDeltaAttention(BasicLinearAttention):
    '''
    Kimi Delta Attention (KDA) attention (Kimi Linear, arXiv:2510.26692).

    On top of Gated DeltaNet's delta rule it replaces the per-head scalar forget gate with a per-channel diagonal forget gate:

        S_t = (I - β_t k_t k_tᵀ) Diag(α_t) S_{t-1} + β_t k_t v_tᵀ
        o_t = q_tᵀ S_t

    where alpha_t ∈ R^{d_k} comes from a low-rank projection (f_proj) and differs per channel; GDN is the
    scalar special case alpha_t = alpha_t·1. The skeleton matches `GatedDeltaAttention`: q/k L2 normalisation,
    depthwise short conv, delta-rule recurrent state, output RMSNorm + output gate, so the cache contract
    and payload stay fully compatible (only the output gate uses a sigmoid, as in fla's FusedRMSNormGated).

    The geometry differs from BasicLinearAttention: the key/query head dim is dk (default = head_dim) while the
    value head dim is dv = dk * expand_v (expanded), so it bypasses the parent reshape_q/reshape_kv and
    rewrites forward entirely, inheriting only the type identity and the hidden_size/num_heads/head_dim fields.
    '''
    def __init__(self, hidden_size, num_heads, head_k_dim=None, expand_v=1.0,
                 conv_size=4, chunk_size=None, bias=False, dropout=0.0,
                 gate_rank=None, allow_neg_eigval=False,
                 value_residual='none', value_residual_lambda=2.0,
                 value_residual_init=0.5, compile_forward=None,
                 compile_mode='reduce-overhead', compile_op=False,
                 compile_op_mode='default', compile_train=None,
                 compile_train_mode='default', **kwargs):
        '''
        Args:
            head_k_dim: key/query head dim dk; None means hidden_size // num_heads.
            expand_v: value head dim multiplier, dv = dk * expand_v (KDA paper default 1.0).
            conv_size: kernel width of the depthwise short conv (default 4).
            chunk_size: chunk length of the chunk-wise parallel path; None (default) derives it from the
                sequence length (64 up to 768, 256 from 3072, else 128). The in-chunk kernel splits by
                powers of two into batched matmuls; the auto setting measured roughly
                2.7 / 4.8 / 10.3 ms at L=512/2048/4096 (B=1,H=8,D=128, fp32).
            gate_rank: low-rank intermediate dim of f_proj / g_proj; None means dv (the paper's choice).
            allow_neg_eigval: if True, β = 2·sigmoid(·) ∈ (0, 2), letting the delta-rule
                matrix (I - β k kᵀ) carry negative eigenvalues (a Kimi Linear option).
            compile_forward: wrap the whole layer forward with torch.compile at inference.
                ``None`` (default) = auto: left off for standalone layers and enabled by the
                training pipelines when ``compile_mode='auto'`` without whole-model compilation;
                pass True/False to force.
                Layer-level fusion mainly removes the string of conv / silu / normalize / gating
                kernel launches; measured here at L=2048: 7.25 → 4.12 ms (reduce-overhead).
                Only applies in eval() with past_key_value None (KV-cache
                decode stays eager, which pairs better with codon.exp.DecodeGraph). Every new
                input shape triggers one compilation (seconds); later calls hit the cache.
            compile_mode: mode passed to torch.compile, default 'reduce-overhead'
                (CUDA Graphs, best when launch-bound); 'default' compiles slower the first time but
                does not occupy a graph pool.
            compile_op: wrap the in-chunk kernel `chunk_kimi_delta_rule` with torch.compile
                (forward + backward, usable in training too). One fwd+bwd of the kernel issues thousands of
                kernels and is dispatch-bound: measured here 10.1 → 3.3 ms at L=512 and
                11.6 → 4.5 ms at L=1024 (bf16, B=1,H=8,D=128, backward included).
                Difference from compile_forward: that one compiles the whole layer and only helps inference;
                this one compiles just the operator and helps in training as well, with a much smaller unit. They need not
                be enabled together; if the whole model is already torch.compile'd, this gain is subsumed.
                Every new input shape (sequence-length change) compiles once more.
            compile_op_mode: mode passed to torch.compile for the operator, default 'default'
                (CUDA Graphs' 'reduce-overhead' is unsafe under autograd).
            compile_train: wrap the whole layer forward with torch.compile in training too (backward included).
                Compiling only the operator (`compile_op`) does not fuse conv/norm/gating;
                layer-level compilation measured 15.4 → 5.3 ms at L=512 and 35.9 → 14.0 ms at
                L=2048 on training fwd+bwd (about 2.6-2.9x, a better deal than `compile_op`'s 2.1x).
                Only applies in `training` with `past_key_value is None`; when enabled together with `compile_op`
                the whole-layer compilation wins (the compiled operator gets inlined).
            compile_train_mode: mode of the whole-layer training compilation, default 'default'
                ('reduce-overhead' enables CUDA Graphs, which is unsafe under autograd).
        '''
        super().__init__(hidden_size=hidden_size, num_heads=num_heads,
                         num_kv_heads=num_heads, dropout=dropout, bias=bias, **kwargs)

        self.dk = head_k_dim or self.head_dim
        self.dv = int(self.dk * expand_v)
        self.conv_size = conv_size
        self.chunk_size = chunk_size
        self.allow_neg_eigval = allow_neg_eigval
        dk_all = self.num_heads * self.dk
        dv_all = self.num_heads * self.dv
        rank = gate_rank or self.dv

        # Override the parent's projections built from head_dim/kv_dim (geometry does not match)
        self.q_proj = nn.Linear(hidden_size, dk_all, bias=bias)
        self.k_proj = nn.Linear(hidden_size, dk_all, bias=bias)
        self.v_proj = nn.Linear(hidden_size, dv_all, bias=bias)
        # Forget gate: low-rank projection to a per-channel log increment - the key KDA-vs-GDN difference
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, rank, bias=False),
            nn.Linear(rank, dk_all, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=bias)   # write strength β
        # Output gate: same low-rank intermediate dim (the paper uses dv)
        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, rank, bias=False),
            nn.Linear(rank, dv_all, bias=True),
        )
        self.o_proj = nn.Linear(dv_all, hidden_size, bias=bias)           # input is dv_all

        # depthwise short conv (padding handled manually to support the cache)
        self.q_conv = nn.Conv1d(dk_all, dk_all, conv_size, groups=dk_all, bias=False)
        self.k_conv = nn.Conv1d(dk_all, dk_all, conv_size, groups=dk_all, bias=False)
        self.v_conv = nn.Conv1d(dv_all, dv_all, conv_size, groups=dv_all, bias=False)

        # Mamba2-style parameterisation: α = exp(-A * softplus(f + dt_bias)), scalar A per head, per-channel dt_bias
        A = torch.empty(self.num_heads).uniform_(1, 16)
        self.A_log = nn.Parameter(A.log())
        dt = torch.exp(torch.rand(dk_all) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        # None = auto (resolved by the training pipeline when compile_mode='auto');
        # standalone layers treat None as disabled, preserving the previous default.
        self.compile_forward = None if compile_forward is None else bool(compile_forward)
        self.compile_mode = compile_mode
        self._compiled_forward = None
        self._compiled_key = None                          # 'eval' / 'train'
        self._compiled_used_mode = None
        self.compile_op = bool(compile_op)
        self.compile_op_mode = compile_op_mode
        self._compiled_chunk = None
        self.compile_train = None if compile_train is None else bool(compile_train)
        self.compile_train_mode = compile_train_mode

        self.o_norm = GatedRMSNorm(self.dv, activation='sigmoid')

        # Value Residual (ResFormer, arXiv:2410.17897): V' = λ1·V_1 + λ2·V (the family's first layer does not mix)
        self.v_res = (ValueResidualGate(value_residual, init=value_residual_init,
                                        constant=value_residual_lambda)
                      if value_residual != 'none' else None)

    @classmethod
    def cache_type(cls):
        return KimiDeltaAttentionLayerCache

    def _conv(self, x, conv, cache):
        return depthwise_causal_conv(x, conv, cache, self.conv_size)

    def _chunk_rule(self):
        '''In-chunk kernel entry: returns the compiled version when compile_op is set, falling back to eager on failure.

        In training, when the whole layer is already handed to `torch.compile` (`compile_train`), the operator gets inlined,
        so the eager version is returned here to avoid nested compilation.
        '''
        if not self.compile_op:
            return chunk_kimi_delta_rule
        if self.compile_train and self.training:
            return chunk_kimi_delta_rule
        if self._compiled_chunk is None:
            try:
                self._compiled_chunk = torch.compile(
                    chunk_kimi_delta_rule, dynamic=False, mode=self.compile_op_mode)
            except Exception:                                  # no dynamo in this environment
                self.compile_op = False
                return chunk_kimi_delta_rule
        return self._compiled_chunk

    def _layer_compiled(self, key, mode):
        '''Fetch the whole-layer compiled artefact for (key, mode); rebuild it when the mode changes.'''
        if (self._compiled_forward is not None and self._compiled_key == key
                and self._compiled_used_mode == mode):
            return self._compiled_forward
        try:
            compiled = torch.compile(self._forward_eager, mode=mode, fullgraph=False)
        except Exception:                                      # no dynamo in this environment
            return None
        self._compiled_forward = compiled
        self._compiled_key = key
        self._compiled_used_mode = mode
        return compiled

    def forward(self, hidden_states, attention_mask=None, output_attentions=False,
                position_emb=None, embedding_start=0, embedding_pos=None,
                past_key_value=None, value_residual_state=None) -> AttentionOutput:
        compiled = None
        if past_key_value is None:                             # KV-cached decode stays eager
            if self.training:
                if self.compile_train:
                    compiled = self._layer_compiled('train', self.compile_train_mode)
                    if compiled is None:
                        self.compile_train = False
            elif self.compile_forward:
                compiled = self._layer_compiled('eval', self.compile_mode)
                if compiled is None:
                    self.compile_forward = False
        if compiled is None:
            return self._forward_eager(
                hidden_states, attention_mask, output_attentions, position_emb,
                embedding_start, embedding_pos, past_key_value,
                value_residual_state)
        try:
            return compiled(
                hidden_states, attention_mask, output_attentions, position_emb,
                embedding_start, embedding_pos, past_key_value,
                value_residual_state)
        except Exception:                                      # compiled version failed -> fall back to eager
            if self.training:
                self.compile_train = False
            else:
                self.compile_forward = False
            self._compiled_forward = None
            self._compiled_key = None
            return self._forward_eager(
                hidden_states, attention_mask, output_attentions, position_emb,
                embedding_start, embedding_pos, past_key_value,
                value_residual_state)

    def _forward_eager(self, hidden_states, attention_mask=None, output_attentions=False,
                       position_emb=None, embedding_start=0, embedding_pos=None,
                       past_key_value=None, value_residual_state=None) -> AttentionOutput:
        B, L, _ = hidden_states.shape

        use_cache = past_key_value is not None
        if use_cache:
            if not isinstance(past_key_value, KimiDeltaAttentionLayerCache):
                raise TypeError(
                    f'KimiDeltaAttention requires KimiDeltaAttentionLayerCache, '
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

        beta = torch.sigmoid(self.b_proj(hidden_states)).transpose(1, 2)   # [B,H,L]
        if self.allow_neg_eigval:
            beta = beta * 2
        # Per-channel log decay: g = -exp(A_log) * softplus(f + dt_bias) <= 0
        g = self.f_proj(hidden_states).view(B, L, self.num_heads, self.dk)
        g = -self.A_log.exp().view(1, 1, -1, 1) * F.softplus(
            g + self.dt_bias.view(1, 1, self.num_heads, self.dk))
        g = g.transpose(1, 2)                                             # [B,H,L,dk]

        compute_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        qf, kf, vf, bf, gf = (t.to(compute_dtype) for t in (q, k, v, beta, g))
        if L == 1:
            o, S = recurrent_kimi_delta_rule(qf, kf, vf, bf, gf, S0)
        else:
            op = self._chunk_rule()
            if op is chunk_kimi_delta_rule:
                o, S = chunk_kimi_delta_rule(qf, kf, vf, bf, gf, S0, self.chunk_size)
            else:
                try:
                    o, S = op(qf, kf, vf, bf, gf, S0, self.chunk_size)
                except Exception:                          # compiled version raised -> fall back to eager
                    self.compile_op = False
                    self._compiled_chunk = None
                    o, S = chunk_kimi_delta_rule(qf, kf, vf, bf, gf, S0, self.chunk_size)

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
