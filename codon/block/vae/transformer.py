'''Parameterizable causal Transformer block with sliding-window KV streaming.

The block is built from the regular codon attention / MLP / LayerNorm
components. All model dimensions, head counts, FFN width, window size,
normalization epsilon, dropouts and attention options are constructor
arguments; no audio-specific width is hardcoded.
'''

from typing import Optional
import torch
import torch.nn as nn
from codon.base import BasicModel

from codon.block.attention.mha import MultiHeadAttention
from codon.block.mlp import MLP
from codon.ops.audio import add_layernorm, try_short_attention
from codon.block.norm import LayerNorm
from codon.model.cache import KVLayerCache

__all__ = [
    'CausalSelfAttention',
    'CausalTransformerBlock',
    'SwiGLUFFN',
]


class CausalSelfAttention(BasicModel):
    '''Causal self-attention backed by :class:`MultiHeadAttention`.

    ``window_size`` follows the token-count convention used by the causal
    audio blocks: it is the number of attended tokens **including the query
    itself** (None = full causal attention). ``MultiHeadAttention`` instead
    counts the maximum index distance, so the value forwarded to it is
    ``window_size - 1``.
    '''

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        window_size: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        qk_norm: bool = False,
        use_gate: bool = False,
        dropout: float = 0.0,
        bias: bool = False,
        rope_dim: int = 0,
        use_triton: bool = False,
        native_gqa: bool = False,
        fuse_qkv: bool = False,
        is_causal: bool = True,
        chunk_size: Optional[int] = None,
        chunk_window_size: Optional[int] = None,
        sink_chunks: int = 0,
        value_residual: str = 'none',
        value_residual_lambda: float = 2.0,
        value_residual_init: float = 0.5,
    ):
        super().__init__()
        if model_dim % num_heads:
            raise ValueError('model_dim must be divisible by num_heads')
        if window_size is not None:
            if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
                raise ValueError(f'window_size must be a positive int or None, got {window_size!r}')
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.attn = MultiHeadAttention(
            hidden_size=model_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            use_qk_norm=qk_norm,
            use_gate=use_gate,
            dropout=dropout,
            bias=bias,
            is_causal=is_causal,
            window_size=None if window_size is None else int(window_size) - 1,
            rope_dim=rope_dim,
            use_triton=use_triton,
            value_residual=value_residual,
            value_residual_lambda=value_residual_lambda,
            value_residual_init=value_residual_init,
            native_gqa=native_gqa,
            fuse_qkv=fuse_qkv,
            chunk_size=chunk_size,
            chunk_window_size=chunk_window_size,
            sink_chunks=sink_chunks,
        )

        self.attn.audio_attention = try_short_attention

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[KVLayerCache] = None,
    ) -> torch.Tensor:
        '''Forward pass; ``past_key_value`` is the per-layer KV cache.'''
        return self.attn(x, past_key_value=past_key_value).output


class SwiGLUFFN(BasicModel):
    '''Gated feed-forward network backed by :meth:`MLP.SwiGLU`.'''

    def __init__(
        self,
        model_dim: int,
        hidden_dim: Optional[int] = None,
        mlp_ratio: float = 4.0,
        bias: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(1, int(model_dim * mlp_ratio))
        if hidden_dim <= 0:
            raise ValueError(f'hidden_dim must be positive, got {hidden_dim!r}')
        self.model_dim = model_dim
        self.hidden_dim = hidden_dim
        self.mlp = MLP.SwiGLU(
            in_features=model_dim,
            hidden_features=hidden_dim,
            out_features=model_dim,
            bias=bias,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''Forward pass.'''
        return self.mlp(x)


class CausalTransformerBlock(BasicModel):
    '''Pre-norm causal Transformer block with sliding-window attention.

    ``swiglu_hidden`` is the hidden width of the SwiGLU feed-forward network;
    when omitted it defaults to ``model_dim * mlp_ratio``. ``window_size`` is
    the number of attended tokens including the query itself (same convention
    as :class:`CausalSelfAttention`). Set ``swiglu_hidden`` explicitly for an
    exact parameter budget.

    Attributes:
        norm1 (LayerNorm): Pre-attention LayerNorm.
        attn (CausalSelfAttention): Causal (optionally windowed) attention.
        norm2 (LayerNorm): Pre-FFN LayerNorm.
        ffn (SwiGLUFFN): SwiGLU feed-forward network.
    '''

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        swiglu_hidden: Optional[int] = None,
        window_size: Optional[int] = None,
        mlp_ratio: float = 4.0,
        num_kv_heads: Optional[int] = None,
        qk_norm: bool = False,
        use_gate: bool = False,
        attention_bias: bool = False,
        mlp_bias: bool = False,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        norm_eps: float = 1e-6,
        rope_dim: int = 0,
        use_triton: bool = False,
        native_gqa: bool = False,
        fuse_qkv: bool = False,
        chunk_size: Optional[int] = None,
        chunk_window_size: Optional[int] = None,
        sink_chunks: int = 0,
        is_causal: bool = True,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.swiglu_hidden = (
            max(1, int(model_dim * mlp_ratio)) if swiglu_hidden is None else swiglu_hidden
        )
        self.window_size = window_size
        self.norm_eps = norm_eps
        self.residual_scale = residual_scale
        self.norm1 = LayerNorm(model_dim, eps=norm_eps)
        self.attn = CausalSelfAttention(
            model_dim,
            num_heads,
            window_size=window_size,
            num_kv_heads=num_kv_heads,
            qk_norm=qk_norm,
            use_gate=use_gate,
            dropout=attn_dropout,
            bias=attention_bias,
            rope_dim=rope_dim,
            use_triton=use_triton,
            native_gqa=native_gqa,
            fuse_qkv=fuse_qkv,
            is_causal=is_causal,
            chunk_size=chunk_size,
            chunk_window_size=chunk_window_size,
            sink_chunks=sink_chunks,
        )
        self.norm2 = LayerNorm(model_dim, eps=norm_eps)
        self.ffn = SwiGLUFFN(
            model_dim,
            hidden_dim=self.swiglu_hidden,
            bias=mlp_bias,
            dropout=mlp_dropout,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[KVLayerCache] = None,
    ) -> torch.Tensor:
        '''Forward pass; ``past_key_value`` is the per-layer KV cache.'''
        update = self.dropout(self.attn(self.norm1(x), past_key_value=past_key_value))
        x, normalized = add_layernorm(x, update, self.norm2, self.residual_scale)
        return x + self.residual_scale * self.dropout(self.ffn(normalized))
