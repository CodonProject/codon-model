from dataclasses import dataclass
from typing import Any, Callable, Optional, Union
import torch
import torch.nn as nn
from codon.base import BasicModel

from codon.block.norm import RMSNorm
from codon.ops import AttentionOutput
from codon.ops.hyper_connections import (
    expand_streams,
    reduce_streams,
    init_static_alpha,
    hyper_width_connection,
    hyper_depth_connection,
)


def _act(tanh: bool):
    return torch.tanh if tanh else (lambda x: x)


class HyperConnection(BasicModel):
    '''
    A single Hyper-Connection (one residual position inside a decoder block).

    The width connection weights the n streams into one branch input; after the branch has run, the depth connection adds its output back to every stream with beta
    (paper Eq.2-5). Static / dynamic (paper Eq.10-13) is controlled by the `dynamic` switch; the dynamic parameters are
    zero-initialised with a small scale, so at initialisation the whole layer is exactly a Pre-Norm residual.

    Args:
        dim: feature dimension d (width of one row of the hyper hidden matrix).
        num_streams: number of residual streams n (the paper's expansion rate).
        layer_index: index k of this connection within the layer, used to initialise a_m = e_{k mod n} (paper Eq.14).
        dynamic: whether to enable dynamic HC (DHC).
        tanh: whether the dynamic term goes through tanh.
        alpha_scale / beta_scale: initial scale of the dynamic width / depth terms, s_alpha / s_beta (the paper uses ~1e-2).
        dropout: dropout on the branch output before it is added back to the residual.
        norm: normalisation applied before computing the dynamic parameters; RMSNorm by default (the paper uses LayerNorm, which is equivalent).
    '''
    def __init__(
        self,
        dim: int,
        num_streams: int = 4,
        layer_index: int = 0,
        dynamic: bool = True,
        tanh: bool = True,
        alpha_scale: float = 1e-2,
        beta_scale: float = 1e-2,
        dropout: float = 0.0,
        norm: Optional[nn.Module] = None,
    ):
        super().__init__()

        if num_streams < 1:
            raise ValueError(f'num_streams must be >= 1, got {num_streams}')

        self.dim = dim
        self.num_streams = num_streams
        self.layer_index = int(layer_index)
        self.dynamic = bool(dynamic)
        self.tanh = bool(tanh)

        self.norm = norm if norm is not None else RMSNorm(dim)

        # Static part (paper Eq.14): a_m = e_{k mod n}, a_r = I, beta = 1
        self.static_alpha = nn.Parameter(init_static_alpha(num_streams, self.layer_index))
        self.static_beta = nn.Parameter(torch.ones(num_streams))

        # Dynamic part (paper Eq.10-13): zero-initialised, and tanh(0) = 0 at initialisation, so the dynamic term is exactly 0
        if self.dynamic:
            self.dynamic_alpha_fn = nn.Parameter(torch.zeros(dim, num_streams + 1))
            self.dynamic_alpha_scale = nn.Parameter(torch.full((), float(alpha_scale)))
            self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim))
            self.dynamic_beta_scale = nn.Parameter(torch.full((), float(beta_scale)))
        else:
            self.register_parameter('dynamic_alpha_fn', None)
            self.register_parameter('dynamic_alpha_scale', None)
            self.register_parameter('dynamic_beta_fn', None)
            self.register_parameter('dynamic_beta_scale', None)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        streams: torch.Tensor,
        branch: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        '''
        Args:
            streams: [n, B, L, d] the current hyper hidden matrix.
            branch: takes the [B, L, d] branch input and returns the [B, L, d] branch output.

        Returns:
            [n, B, L, d] the updated hyper hidden matrix.
        '''
        if streams.shape[0] != self.num_streams:
            raise ValueError(
                f'expected {self.num_streams} residual streams, got {streams.shape[0]}'
            )

        normed = self.norm(streams)
        branch_input, residual_streams, beta = hyper_width_connection(
            streams=streams,
            normed=normed,
            static_alpha=self.static_alpha,
            dynamic_alpha_fn=self.dynamic_alpha_fn,
            dynamic_alpha_scale=self.dynamic_alpha_scale,
            tanh=self.tanh,
            static_beta=self.static_beta,
            dynamic_beta_fn=self.dynamic_beta_fn,
            dynamic_beta_scale=self.dynamic_beta_scale,
        )

        branch_output = branch(branch_input)

        return hyper_depth_connection(
            residual_streams, self.dropout(branch_output), beta
        )


@dataclass
class HyperConnectionOutput:
    '''Output shaped like the hyper hidden matrix; the fields match the decoder's DecoderOutput so the model loop can pass it straight through.'''
    output: torch.Tensor
    past_key_value: Optional[Any] = None
    attention_weights: Optional[torch.Tensor] = None
    payload: Optional[dict] = None


class HyperConnectionBlock(BasicModel):
    '''
    Replaces the two residual connections (attention and FFN) of a decoder block (`GDNDecoder` / `GQADecoder` etc.)
    with Hyper-Connections.

    The internal structure must match chord's decoder:
        attn_norm -> attn -> dropout -> (+residual)
        ffn_norm  -> ffn  -> dropout -> (+residual)
    Each of the two connections has one `HyperConnection`, with indices advancing as 2*block_index and 2*block_index + 1,
    so that a_m initialisation cycles through different streams (the paper's Eq.14, k mod n).

    Input and output are both the [n, B, L, d] hyper hidden matrix; expand / reduce happens once in the model, outside the loop.
    `attn` exposes the inner attention directly, so existing logic such as `build_cache(layer.attn)` needs no awareness of the wrapper.
    '''
    def __init__(
        self,
        inner: nn.Module,
        dim: int = None,
        num_streams: int = 4,
        block_index: int = 0,
        dynamic: bool = True,
        tanh: bool = True,
        alpha_scale: float = 1e-2,
        beta_scale: float = 1e-2,
        dropout: float = 0.0,
    ):
        super().__init__()

        # HybridDecoder-style pure-delegation wrappers are allowed: unwrap all the way down to the block that really owns attn/ffn,
        # so that the branch parameter keys in the checkpoint match the unwrapped case (old weights load directly).
        block = inner
        while not hasattr(block, 'attn_norm'):
            if not hasattr(block, 'inner'):
                raise AttributeError(
                    f'HyperConnectionBlock expects a decoder block exposing '
                    f'attn_norm / ffn_norm, got {type(block).__name__}'
                )
            block = block.inner

        for name in ('attn_norm', 'attn', 'ffn_norm', 'ffn'):
            if not hasattr(block, name):
                raise AttributeError(
                    f'HyperConnectionBlock expects inner module to expose {name!r}'
                )

        self.inner = block
        self.attn = block.attn
        self.dim = int(dim if dim is not None else getattr(block, 'model_dim', 0) or 0)
        self.num_streams = int(num_streams)
        self.block_index = int(block_index)

        if self.dim <= 0:
            raise ValueError('HyperConnectionBlock requires a positive `dim`')

        self.hc_attn = HyperConnection(
            dim=self.dim,
            num_streams=self.num_streams,
            layer_index=2 * self.block_index,
            dynamic=dynamic, tanh=tanh,
            alpha_scale=alpha_scale, beta_scale=beta_scale,
            dropout=dropout,
        )
        self.hc_ffn = HyperConnection(
            dim=self.dim,
            num_streams=self.num_streams,
            layer_index=2 * self.block_index + 1,
            dynamic=dynamic, tanh=tanh,
            alpha_scale=alpha_scale, beta_scale=beta_scale,
            dropout=dropout,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: Any = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[Any] = None,
        value_residual_state: Optional[Any] = None,
    ) -> HyperConnectionOutput:
        '''
        Args:
            hidden_states: [n, B, L, d] the hyper hidden matrix (n = num_streams).
            All other arguments are exactly those of the inner decoder block (attention_mask / position_emb / cache etc.).

        Returns:
            HyperConnectionOutput: output is [n, B, L, d]; cache / attention weights come from
            the inner attention's return value.
        '''
        if hidden_states.shape[0] != self.num_streams:
            raise ValueError(
                f'expected hidden_states with {self.num_streams} residual streams, '
                f'got shape {tuple(hidden_states.shape)}'
            )

        inner = self.inner
        rope = position_emb if position_emb is not None else getattr(inner, 'rope_emb', None)
        attn_output_box = {}

        def attn_branch(branch_input: torch.Tensor) -> torch.Tensor:
            out = inner.attn(
                hidden_states=inner.attn_norm(branch_input),
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=rope,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
                past_key_value=past_key_value,
                value_residual_state=value_residual_state,
            )
            attn_output_box['output'] = out
            return inner.dropout(out.output)

        def ffn_branch(branch_input: torch.Tensor) -> torch.Tensor:
            return inner.dropout(inner.ffn(inner.ffn_norm(branch_input)))

        streams = self.hc_attn(hidden_states, attn_branch)
        streams = self.hc_ffn(streams, ffn_branch)

        attn_out: AttentionOutput = attn_output_box['output']
        return HyperConnectionOutput(
            output=streams,
            past_key_value=attn_out.past_key_value,
            attention_weights=attn_out.attention_weights,
            payload=attn_out.payload,
        )
