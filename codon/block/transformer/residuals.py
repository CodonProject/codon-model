'''Residual topologies (cross-layer residual state) for configurable Transformer layers.'''
from dataclasses import dataclass
from typing import Any, Optional
import torch

from codon.ops.attention_residuals import AttnResState
from codon.ops.hyper_connections import expand_streams, reduce_streams


@dataclass
class StreamResidualState:
    '''Residual state for Hyper-Connections: ``[num_streams, B, L, D]`` streams.'''
    streams: torch.Tensor


class ResidualTopology:
    '''
    Stateless runtime contract for a residual topology.

    The topology object holds no parameters; per-layer parameters (e.g. the
    ``HyperConnection`` modules or AttnRes mixers) live on the layer itself.
    A topology only manages the cross-layer residual state:

    - ``init_state(x)``: build the initial state from ``x`` shaped ``[B, L, D]``.
    - ``begin_layer(state, layer_index)``: advance the per-layer bookkeeping
      before a layer runs (returns a new state object; never mutates in place).
    - ``finalize(state)``: reduce the state back to ``[B, L, D]``.
    '''
    kind: Optional[str] = None
    stateful = True

    def init_state(self, hidden_states: torch.Tensor):
        raise NotImplementedError

    def begin_layer(self, state: Any, layer_index: int = 0):
        raise NotImplementedError

    def finalize(self, state: Any) -> torch.Tensor:
        raise NotImplementedError


class HyperTopology(ResidualTopology):
    '''
    Hyper-Connections topology: expands the hidden states into ``num_streams``
    residual streams (``[n, B, L, D]``) and sums them back at the exit.
    '''
    kind = 'hyper'

    def __init__(self, num_streams: int = 4):
        self.num_streams = int(num_streams)
        if self.num_streams < 1:
            raise ValueError(f'num_streams must be >= 1, got {self.num_streams}')

    def init_state(self, hidden_states: torch.Tensor):
        return StreamResidualState(streams=expand_streams(hidden_states, self.num_streams))

    def begin_layer(self, state: Any, layer_index: int = 0):
        return state

    def finalize(self, state: Any) -> torch.Tensor:
        streams = state.streams if isinstance(state, StreamResidualState) else state
        return reduce_streams(streams)


class AttnResTopology(ResidualTopology):
    '''
    Attention-Residuals topology (Kimi AttnRes).

    The state is an :class:`AttnResState` with a list of completed blocks and an
    optional partial block.  At every ``block_size`` layers the partial block is
    sealed into ``blocks`` before the layer runs.
    '''
    kind = 'attn_res'

    def __init__(self, block_size: int = 1):
        self.block_size = int(block_size)
        if self.block_size < 1:
            raise ValueError(f'block_size must be >= 1, got {self.block_size}')

    def init_state(self, hidden_states: torch.Tensor):
        return AttnResState(blocks=[], partial_block=hidden_states)

    def begin_layer(self, state: Any, layer_index: int = 0):
        if not isinstance(state, AttnResState):
            raise TypeError(
                f'AttnRes topology expects an AttnResState, got {type(state).__name__}'
            )
        if (layer_index % self.block_size == 0) and state.partial_block is not None:
            return AttnResState(
                blocks=list(state.blocks) + [state.partial_block],
                partial_block=None,
            )
        return state

    def finalize(self, state: Any) -> torch.Tensor:
        if not isinstance(state, AttnResState):
            raise TypeError(
                f'AttnRes topology expects an AttnResState, got {type(state).__name__}'
            )
        if state.partial_block is not None:
            return state.partial_block
        if state.blocks:
            return state.blocks[-1]
        raise ValueError('AttnRes state has neither a partial block nor completed blocks.')


__all__ = [
    'StreamResidualState',
    'ResidualTopology',
    'HyperTopology',
    'AttnResTopology',
]
