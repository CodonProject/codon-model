'''Bidirectional Transformer encoder layer and stack.'''
from typing import Optional, Sequence, Union
import torch
import torch.nn as nn
from codon.base import BasicModel

from codon.block.embedding import BasicEmbedding
from .base import _TransformerDecoder
from .builders import build_norm
from .outputs import TransformerEncoderOutput
from .config import DecoderLayerConfig, EncoderConfig, _plain_kwargs


class EncoderLayer(_TransformerDecoder):
    '''
    Transformer encoder layer with bidirectional self-attention by default.

    It accepts the same building blocks, configuration and hooks as
    :class:`DecoderLayer` (ready-made ``attn`` / ``ffn`` modules, registry names,
    ``DecoderLayerConfig``, pre/post norm, parallel residual, ``_attention_block`` /
    ``_feedforward_block`` / ``flow`` overrides, ...), but attention runs with
    ``is_causal=False`` by default. Pass ``is_causal=True`` to make it causal.

    Args:
        *args: Positional arguments forwarded to :class:`DecoderLayer`.
        is_causal (bool, optional): Whether self-attention is causal. Defaults to False
            (bidirectional).
        **kwargs: Keyword arguments forwarded to :class:`DecoderLayer`.

    Examples:
        >>> layer = EncoderLayer(model_dim=256, num_heads=4)
        >>> out = layer(x, attention_mask=padding_mask)  # out.output: [B, L, D]
        >>> layer = EncoderLayer(
        ...     attn=MultiHeadAttention(256, 4, is_causal=False),
        ...     ffn=MLP.SwiGLU(256),
        ... )
    '''
    def __init__(self, *args, is_causal: Optional[bool] = None, **kwargs):
        if is_causal is None:
            config = kwargs.get('config')
            if config is not None:
                ak = _plain_kwargs(config.attn_kwargs) if config.attn_kwargs is not None else {}
                if 'is_causal' in ak:
                    is_causal = bool(ak['is_causal'])
                else:
                    is_causal = bool(getattr(config, 'is_causal', False))
            else:
                is_causal = False
        super().__init__(*args, is_causal=is_causal, **kwargs)


class TransformerEncoder(BasicModel):
    '''
    Stack of bidirectional Transformer encoder layers.

    A minimal encoder::

        enc = TransformerEncoder(model_dim=256, num_heads=4, num_layers=6)
        out = enc(x, attention_mask=mask).output   # [B, L, 256]

    Customize every layer with the same ``attn`` / ``ffn`` / ``norm`` / ``residual``
    options as the decoder layers, or pass ready-made ``layers`` (for example a list
    of :class:`EncoderLayer` with different modules per layer).

    Args:
        model_dim (int, optional): Model dimension. Defaults to 1024 (or inferred from
            ``layers[0].model_dim`` when ``layers`` is given).
        num_heads (int, optional): Number of attention heads. Defaults to 16.
        num_kv_heads (int, optional): Number of KV heads (GQA). Defaults to 4.
        num_layers (int, optional): Number of layers. Defaults to 6.
        dropout (float, optional): Dropout probability. Defaults to 0.1.
        attn (str or nn.Module, optional): Attention kind or module for every layer.
            Module instances are only allowed when ``num_layers == 1``; otherwise pass
            ``layers``. Defaults to ``'mha'``.
        attn_kwargs (dict, optional): Extra attention kwargs. Defaults to None.
        ffn (str or nn.Module or None, optional): Feed-forward kind or module.
            Defaults to ``'swiglu'``.
        ffn_kwargs (dict, optional): Extra feed-forward kwargs. Defaults to None.
        norm (str, optional): ``'pre'`` or ``'post'`` normalization placement. Defaults to ``'pre'``.
        norm_type (str, optional): Normalization type for layers and the final norm. Defaults to ``'rmsnorm'``.
        residual (str, optional): Residual function or ``'parallel'``. Defaults to ``'add'``.
        residual_kwargs (dict, optional): Keyword arguments for a stateful residual topology
            (``residual='hyper'``/``'attn_res'``). Defaults to None.
        final_norm (bool, optional): Append a final norm after the last layer. Defaults to True.
        layers (Sequence[nn.Module], optional): Externally built encoder layers. When
            provided, ``model_dim``/``num_heads``/``num_kv_heads``/``num_layers``/``dropout``/
            ``attn*``/``ffn*``/``norm``/``residual`` are ignored (``norm_type`` is still
            used for the optional final norm). Defaults to None.
        gradient_checkpointing (bool, optional): Enable gradient checkpointing in every
            layer. Defaults to False.
    '''
    def __init__(
        self,
        model_dim: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        num_layers: int = 6,
        dropout: float = 0.1,
        attn: Optional[Union[str, nn.Module]] = 'mha',
        attn_kwargs: Optional[dict] = None,
        ffn: Optional[Union[str, nn.Module]] = 'swiglu',
        ffn_kwargs: Optional[dict] = None,
        norm: str = 'pre',
        norm_type: str = 'rmsnorm',
        residual: str = 'add',
        residual_kwargs: Optional[dict] = None,
        final_norm: bool = True,
        layers: Optional[Sequence[nn.Module]] = None,
        gradient_checkpointing: bool = False,
        config: Optional[Union['EncoderConfig', 'DecoderLayerConfig']] = None,
    ):
        super().__init__()
        if config is not None and layers is not None:
            raise ValueError('Pass either `layers` or `config`, not both.')
        if config is not None:
            model_dim = config.model_dim
            dropout = config.dropout
            norm = config.norm
            norm_type = config.norm_type
            residual = config.residual
            final_norm = bool(getattr(config, 'final_norm', final_norm))
            gradient_checkpointing = bool(getattr(config, 'gradient_checkpointing', gradient_checkpointing))
            num_layers = int(getattr(config, 'num_layers', num_layers))
        self.gradient_checkpointing = bool(gradient_checkpointing)

        if layers is not None:
            layers = list(layers)
            if not layers:
                raise ValueError('`layers` must contain at least one layer.')
            model_dim = getattr(layers[0], 'model_dim', model_dim)
        elif config is not None:
            if num_layers < 1:
                raise ValueError('`num_layers` must be at least 1.')
            layers = [EncoderLayer(config=config, idx=i) for i in range(num_layers)]
        else:
            if (isinstance(attn, nn.Module) or isinstance(ffn, nn.Module)) and num_layers > 1:
                raise ValueError(
                    'attn/ffn module instances cannot be shared across encoder layers; '
                    'pass `layers=[EncoderLayer(...), ...]` instead.'
                )
            layers = [
                EncoderLayer(
                    model_dim=model_dim,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    dropout=dropout,
                    attn=attn,
                    attn_kwargs=dict(attn_kwargs) if attn_kwargs else None,
                    ffn=ffn,
                    ffn_kwargs=dict(ffn_kwargs) if ffn_kwargs else None,
                    norm=norm,
                    norm_type=norm_type,
                    residual=residual,
                    residual_kwargs=dict(residual_kwargs) if residual_kwargs else None,
                    idx=i,
                )
                for i in range(num_layers)
            ]

        self.model_dim = model_dim
        self.layers = nn.ModuleList(layers)
        if self.gradient_checkpointing:
            self.set_checkpoint(True)
        self.norm = build_norm(norm_type, model_dim) if final_norm else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        position_emb: Optional[BasicEmbedding] = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: Optional[torch.Tensor] = None,
    ) -> TransformerEncoderOutput:
        '''
        Forward pass of the Transformer encoder.

        Args:
            hidden_states (torch.Tensor): Input hidden states ``[B, L, D]``.
            attention_mask (torch.Tensor, optional): Padding mask ``[B, L]`` (1 = keep, 0 = pad)
                or an additive/broadcastable mask. Defaults to None (no masking, full attention).
            output_attentions (bool, optional): Return per-layer attention weights. Defaults to False.
            output_hidden_states (bool, optional): Return the input and every layer's output
                (before the final norm). Defaults to False.
            position_emb (BasicEmbedding, optional): Positional embedding module. Defaults to None.
            embedding_start (int or torch.Tensor, optional): Starting position for positional embedding. Defaults to 0.
            embedding_pos (torch.Tensor, optional): Explicit positions for positional embedding. Defaults to None.

        Returns:
            TransformerEncoderOutput: Final hidden states plus optional per-layer outputs.
        '''
        x = hidden_states
        layer_in = x
        all_attentions = [] if output_attentions else None
        all_hidden_states = [x] if output_hidden_states else None
        aux_loss = None
        for layer in self.layers:
            out = layer(
                hidden_states=layer_in,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=position_emb,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
            )
            x = out.output
            layer_in = out.residual_state if out.residual_state is not None else x
            if all_hidden_states is not None:
                all_hidden_states.append(x)
            if all_attentions is not None and out.attention_weights is not None:
                all_attentions.append(out.attention_weights)
            if out.aux_loss is not None:
                aux_loss = out.aux_loss if aux_loss is None else aux_loss + out.aux_loss
        if self.norm is not None:
            x = self.norm(x)
        return TransformerEncoderOutput(
            output=x,
            attention_weights=all_attentions,
            aux_loss=aux_loss,
            hidden_states=all_hidden_states,
        )
