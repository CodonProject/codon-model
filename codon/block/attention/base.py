from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel
from codon.ops import AttentionOutput
from codon.block.embedding import BasicEmbedding
from codon.model.cache import BasicLayerCache, LinearAttentionLayerCache

from abc import ABC, abstractmethod


def depthwise_causal_conv(x, conv, cache, conv_size):
    '''Causal depthwise conv over the sequence with a rolling cache.

    Shared by the gated linear-attention layers (GDN / KDA): the last
    ``conv_size - 1`` inputs are carried across decode steps so each token
    only convolves over its own prefix. Returns ``(silu(conv(...)), new_cache)``.
    '''
    B, L, D = x.shape
    x = x.transpose(1, 2)
    if cache is None:
        cache = x.new_zeros(B, D, conv_size - 1)
    xc = torch.cat([cache, x], dim=-1)
    new_cache = xc[..., -(conv_size - 1):]
    return F.silu(conv(xc)).transpose(1, 2), new_cache


class BasicAttention(BasicModel, ABC):
    '''
    Abstract contract base class for attention modules.

    It unifies the geometric conventions shared by every attention mechanism (head split, compressed KV dim, ...) and the
    forward signature, and requires each path to return codon.ops.AttentionOutput.
    The concrete mechanism (softmax / linear kernel / Fourier ...) is implemented by subclasses.

    Subclasses should:
        - call super().__init__() in __init__ to derive the geometry;
        - implement the abstract forward;
        - override cache_type() to return the matching BasicLayerCache subclass.

    Attributes:
        hidden_size (int): hidden dimension.
        num_heads (int): number of attention heads.
        num_kv_heads (int): number of GQA KV heads (defaults to num_heads).
        head_dim (int): per-head dimension = hidden_size // num_heads.
        kv_dim (int): KV projection output dim = num_kv_heads * head_dim.
        num_kv_queries (int): query heads per KV group = num_heads // num_kv_heads.
    '''
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()

        if num_kv_heads is None:
            num_kv_heads = num_heads

        assert hidden_size % num_heads == 0, 'hidden_size must be divisible by num_heads'
        assert num_heads % num_kv_heads == 0, 'num_heads must be divisible by num_kv_heads'

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_queries = num_heads // num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim

    # ---- cache selection for the inference path ----
    @classmethod
    def cache_type(cls) -> type:
        '''Return the BasicLayerCache subclass this mechanism needs (used by build_cache routing).'''
        return BasicLayerCache

    # ---- geometry helpers ----
    def reshape_q(
        self,
        hidden_states: torch.Tensor,
        q_len: int,
        batch_size: int,
    ) -> torch.Tensor:
        '''[B, L, D] -> [B, num_heads, L, head_dim]'''
        q = hidden_states.view(batch_size, q_len, self.num_heads, self.head_dim)
        return q.transpose(1, 2)

    def reshape_kv(
        self,
        kv_states: torch.Tensor,
        seq_len: int,
        batch_size: int,
    ) -> torch.Tensor:
        '''[B, L, D] -> [B, num_kv_heads, L, head_dim]'''
        kv = kv_states.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        return kv.transpose(1, 2)

    @abstractmethod
    def forward(self, *args, **kwargs) -> AttentionOutput:
        '''Run this mechanism's attention forward and return AttentionOutput.'''
        raise NotImplementedError


class BasicLinearAttention(BasicAttention):
    '''
    Standalone implementation of Linear Attention (Katharopoulos et al., 2020).

    Factorising the kernel brings attention down from O(L^2) to O(L):
        standard softmax attention  y_i = sum_j softmax(q_i · k_j) v_j
        linear kernel equivalent   y_i = phi(q_i)^T S_i / (phi(q_i)^T z_i)
        where S_i = sum_{j<=i} phi(k_j) v_j^T   (causal prefix accumulator state)
              z_i = sum_{j<=i} phi(k_j)        (normalisation denominator)

    The default kernel is phi(x) = elu(x) + 1. This module is self-contained and does not depend on apply_attention /
    the softmax path; the KV cache uses LinearAttentionLayerCache (fixed-size state recurrence),
    so decode cost is independent of sequence length.

    Attributes:
        q_proj (nn.Linear): query projection.
        k_proj (nn.Linear): key projection (GQA-compressed to num_kv_heads).
        v_proj (nn.Linear): value projection (GQA-compressed to num_kv_heads).
        o_proj (nn.Linear): output projection.
    '''
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
        feature_map: str = 'elu',
        eps: float = 1e-6,
        **kwargs,
    ):
        '''
        Args:
            hidden_size (int): hidden dimension.
            num_heads (int): number of attention heads.
            num_kv_heads (int, optional): number of KV heads; None means the same as num_heads.
            dropout (float): output dropout probability.
            bias (bool): whether the projections carry a bias.
            feature_map (str): kernel feature map, 'elu' (elu(x)+1) or 'identity'.
            eps (float): guard against a zero normalisation denominator.
        '''
        super().__init__(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            **kwargs,
        )

        self.dropout = nn.Dropout(dropout)
        self.feature_map = feature_map.lower()
        self.eps = eps

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

    @classmethod
    def cache_type(cls) -> type:
        return LinearAttentionLayerCache

    # ---- kernel feature map ----
    def _feature(self, x: torch.Tensor) -> torch.Tensor:
        '''phi(x): map [B, H, L, D] into feature space (D unchanged).'''
        if self.feature_map == 'elu':
            return F.elu(x, alpha=1.0) + 1.0
        if self.feature_map == 'identity':
            return x
        raise ValueError(f"Unsupported feature_map: {self.feature_map!r}. Use 'elu' or 'identity'.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: BasicEmbedding = None,
        embedding_start: int = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[BasicLayerCache] = None,
    ) -> AttentionOutput:
        '''
        Linear attention forward.

        Two call forms are supported:
          - Prefill / full sequence: past_key_value is None (or empty), running the prefix
            state recurrence over the whole segment to produce per-position outputs;
          - Single decode step: pass a LinearAttentionLayerCache that already holds the state to advance one
            token, returning that token's attention output and updating the cache.

        Note: this implementation does not consume attention_mask / position_emb - a linear kernel has no softmax
        mask semantics, and RoPE does not combine directly with a recurrent linear kernel.
        '''
        batch_size, q_len, _ = hidden_states.shape

        # 1. projection + reshape to [B, H, L, D]
        q = self.reshape_q(self.q_proj(hidden_states), q_len, batch_size)   # query heads H
        k = self.reshape_kv(self.k_proj(hidden_states), q_len, batch_size)  # KV heads Hk
        v = self.reshape_kv(self.v_proj(hidden_states), q_len, batch_size)

        q_feat = self._feature(q)
        k_feat = self._feature(k)

        # Whether the normalisation denominator is enabled (needed by the elu+1 kernel; the identity kernel is unbounded, so disabling it is common)
        use_norm = self.feature_map == 'elu'

        # 2. prepare the cache
        if past_key_value is None:
            past_key_value = LinearAttentionLayerCache()
        if not isinstance(past_key_value, LinearAttentionLayerCache):
            raise TypeError(
                f'BasicLinearAttention requires LinearAttentionLayerCache, got {type(past_key_value).__name__}'
            )

        # 3. per-token causal state recurrence
        # Keep the running state in local (differentiable) tensors so every token receives gradients;
        # the cache is updated once at the end with the detached total increment, so subsequent
        # (inference) steps still see the accumulated state. Updating the cache inside the loop would
        # detach the past state and cut the gradient of all earlier tokens.
        running_state = past_key_value.state
        running_norm = past_key_value.norm_state if (use_norm and past_key_value.norm_state is not None) else None
        total_state_inc = None
        total_norm_inc = None
        outputs = []
        for t in range(q_len):
            q_t = q_feat[:, :, t:t+1, :]     # [B, H, 1, D]
            k_t = k_feat[:, :, t:t+1, :]     # [B, Hk, 1, D]
            v_t = v[:, :, t:t+1, :]          # [B, Hk, 1, D]

            # GQA: tile each KV head num_kv_queries times so the head order matches the query heads
            # (the same order as MHA's [kv0 x G, kv1 x G, ...] reshape expansion)
            if self.num_kv_queries > 1:
                k_g = k_t.repeat_interleave(self.num_kv_queries, dim=1)
                v_g = v_t.repeat_interleave(self.num_kv_queries, dim=1)
            else:
                k_g, v_g = k_t, v_t

            state_inc = torch.matmul(k_g.transpose(-1, -2), v_g)   # [B, H, D, Dv]
            norm_inc = k_g.sum(dim=-1) if use_norm else None       # [B, H, 1]

            # Compute the output with the state that already includes this step -> causal (the current token sees itself)
            running_state = state_inc if running_state is None else (running_state + state_inc)
            if use_norm:
                running_norm = norm_inc if running_norm is None else (running_norm + norm_inc)
            S_t = running_state
            z_t = running_norm if use_norm else None

            num = torch.matmul(q_t, S_t)                           # [B, H, 1, Dv]
            if z_t is not None:
                denom = (q_t * z_t.unsqueeze(-1)).sum(dim=-1, keepdim=True)  # [B, H, 1, 1]
                num = num / (denom + self.eps)

            out = num.transpose(1, 2).reshape(batch_size, 1, self.num_heads * self.head_dim)  # [B,1,D]
            outputs.append(out)

            total_state_inc = state_inc if total_state_inc is None else (total_state_inc + state_inc)
            if norm_inc is not None:
                total_norm_inc = norm_inc if total_norm_inc is None else (total_norm_inc + norm_inc)

        # Accumulate the total state into the cache (for the next token/segment)
        past_key_value.update(
            total_state_inc.detach(),
            steps=q_len,
            norm_increment=total_norm_inc.detach() if total_norm_inc is not None else None,
        )

        output = torch.cat(outputs, dim=1)                         # [B, L, D]
        output = self.o_proj(self.dropout(output))

        return AttentionOutput(
            output=output,
            attention_weights=None,
            past_key_value=past_key_value,
        )
