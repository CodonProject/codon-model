'''Output containers for Transformer decoder and encoder layers.'''
from dataclasses import dataclass
from typing import Any, List, Optional
import torch

from codon.block.embedding import BasicEmbedding
from codon.model.cache import BasicLayerCache


@dataclass
class FlowOutput:
    '''
    Output from the flow (feed-forward) layer.

    Args:
        output (torch.Tensor): The output tensor.
        aux_loss (Optional[torch.Tensor], optional): Auxiliary loss (e.g., for MoE). Defaults to None.
    '''
    output: torch.Tensor
    aux_loss: Optional[torch.Tensor] = None


@dataclass
class TransformerDecoderOutput:
    '''
    Output from the Transformer Decoder layer.

    Args:
        idx (str): Identifier for the layer.
        output (torch.Tensor): The output hidden states.
        attention_weights (Optional[torch.Tensor], optional): Attention weights. Defaults to None.
        attention_mask (Optional[torch.Tensor], optional): Attention mask used. Defaults to None.
        aux_loss (Optional[torch.Tensor], optional): Auxiliary loss from the flow layer. Defaults to None.
        past_key_value (Optional[Tuple[torch.Tensor, torch.Tensor]], optional): KV cache for the current step. Defaults to None.
        use_emb (Optional[torch.Tensor], optional): Positional embedding module used. Defaults to None.
        emb_start (Optional[int], optional): Start position for embedding. Defaults to 0.
        emb_pos (Optional[torch.Tensor], optional): Explicit positions for embedding. Defaults to None.
        residual_state (Optional[Any], optional): State of a stateful residual topology
            (``StreamResidualState`` for ``residual='hyper'``, ``AttnResState`` for
            ``residual='attn_res'``). ``output`` is the reduced ``[B, L, D]`` view; stacks
            pass this state to the next layer. Defaults to None.
    '''
    idx: str
    output: torch.Tensor
    attention_weights: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    past_key_value: Optional[BasicLayerCache] = None
    use_emb: Optional[BasicEmbedding] = None
    emb_start: Optional[int] = 0
    emb_pos: Optional[torch.Tensor] = None
    residual_state: Optional[Any] = None


@dataclass
class TransformerEncoderOutput:
    '''
    Output from a stack of Transformer encoder layers.

    Args:
        output (torch.Tensor): Final hidden states ``[B, L, D]`` after the optional final norm.
        attention_weights (Optional[List[torch.Tensor]], optional): Per-layer attention weights
            (only when ``output_attentions=True``). Defaults to None.
        aux_loss (Optional[torch.Tensor], optional): Sum of auxiliary losses from all layers
            (e.g., MoE loads). Defaults to None.
        hidden_states (Optional[List[torch.Tensor]], optional): Input hidden states followed by
            each layer's output before the final norm (only when ``output_hidden_states=True``).
            Defaults to None.
    '''
    output: torch.Tensor
    attention_weights: Optional[List[torch.Tensor]] = None
    aux_loss: Optional[torch.Tensor] = None
    hidden_states: Optional[List[torch.Tensor]] = None
