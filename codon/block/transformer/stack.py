'''Build Transformer decoder stacks from :class:`DecoderLayerConfig` objects.

The helper removes the repetitive layer-loop, final-norm and Engram-insertion
bookkeeping from models built on :class:`codon.block.Stack`:

    from codon.block import DecoderLayerConfig, EngramConfig, build_decoder_stack

    cfg = DecoderLayerConfig(model_dim=256, num_heads=4, num_kv_heads=2)
    engram_cfg = EngramConfig(
        vocab_size=32000, hidden_size=256, ngram_orders=(2, 3),
        num_heads=4, head_dim=16, table_size=4099,
    )
    stack = build_decoder_stack(
        cfg, num_layers=6, engram_config=engram_cfg, engram_layers=(2,),
    )
    out = stack(x, input_ids=input_ids, document_ids=document_ids)

Engram layers are inserted *after* the selected decoder layers (``engram_layers``
uses decoder-layer indices, not Stack indices).  Engram outputs provide the
``.output`` attribute expected by :class:`codon.block.Stack`, so no wrapper is
needed.
'''
from typing import Mapping, Optional, Sequence, Union

import torch.nn as nn

from codon.block.engram import Engram, EngramConfig
from codon.block.stack import Stack
from .base import DecoderLayer
from .builders import build_norm, is_residual_topology
from .config import DecoderLayerConfig


__all__ = ['build_decoder_stack']


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}.')
    return value


def _resolve_layer_configs(
    config: Union[DecoderLayerConfig, Sequence[DecoderLayerConfig]],
    num_layers: Optional[int],
) -> list:
    if isinstance(config, DecoderLayerConfig):
        if num_layers is None:
            raise ValueError(
                'num_layers is required when config is a single DecoderLayerConfig; '
                'pass num_layers=... or a sequence of configs.'
            )
        count = _positive_int(num_layers, 'num_layers')
        configs = [config] * count
    else:
        if isinstance(config, (str, bytes, Mapping)) or not hasattr(config, '__iter__'):
            raise TypeError(
                'config must be a DecoderLayerConfig or a sequence of DecoderLayerConfig '
                f'objects, got {type(config).__name__}.'
            )
        configs = list(config)
        if not configs:
            raise ValueError('config must contain at least one DecoderLayerConfig.')
        for index, item in enumerate(configs):
            if not isinstance(item, DecoderLayerConfig):
                raise TypeError(
                    f'config[{index}] must be a DecoderLayerConfig, got {type(item).__name__}.'
                )
        if num_layers is not None:
            count = _positive_int(num_layers, 'num_layers')
            if count != len(configs):
                raise ValueError(
                    f'num_layers={count} does not match len(config)={len(configs)}; '
                    'pass either num_layers or a config per layer.'
                )

    model_dim = configs[0].model_dim
    for index, cfg in enumerate(configs[1:], start=1):
        if cfg.model_dim != model_dim:
            raise ValueError(
                f'All decoder layer configs must share the same model_dim; '
                f'config[0] has {model_dim}, config[{index}] has {cfg.model_dim}.'
            )
    return configs


def _resolve_engram_layers(
    engram_layers,
    engram_config: Optional[EngramConfig],
    num_layers: int,
) -> tuple:
    if engram_config is not None and not isinstance(engram_config, EngramConfig):
        raise TypeError(
            f'engram_config must be an EngramConfig or None, got {type(engram_config).__name__}.'
        )
    if engram_layers is None:
        layers = ()
    elif isinstance(engram_layers, bool):
        raise TypeError('engram_layers must be an int index or a sequence of int indices.')
    elif isinstance(engram_layers, int):
        layers = (engram_layers,)
    elif isinstance(engram_layers, (str, bytes)) or not hasattr(engram_layers, '__iter__'):
        raise TypeError('engram_layers must be an int index or a sequence of int indices.')
    else:
        layers = tuple(engram_layers)

    for index in layers:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(
                f'engram_layers indices must be integers, got {index!r} ({type(index).__name__}).'
            )
        if not 0 <= index < num_layers:
            raise ValueError(
                f'engram_layers index {index} is out of range [0, {num_layers}).'
            )
    if len(set(layers)) != len(layers):
        duplicates = sorted({index for index in layers if layers.count(index) > 1})
        raise ValueError(f'engram_layers contains duplicate indices: {duplicates}.')
    layers = tuple(sorted(layers))

    if layers and engram_config is None:
        raise ValueError(
            'engram_layers was provided but engram_config is None; '
            'pass an EngramConfig or remove engram_layers.'
        )
    if engram_config is not None and not layers:
        raise ValueError(
            'engram_config was provided but engram_layers is empty; '
            'pass e.g. engram_layers=(2,).'
        )
    return layers


def build_decoder_stack(
    config: Union[DecoderLayerConfig, Sequence[DecoderLayerConfig]],
    *,
    num_layers: Optional[int] = None,
    final_norm: Union[bool, nn.Module, None] = True,
    gradient_checkpointing: bool = False,
    engram_config: Optional[EngramConfig] = None,
    engram_layers=(),
) -> Stack:
    '''Build a :class:`Stack` of decoder layers with optional Engram memory blocks.

    Args:
        config: One shared :class:`DecoderLayerConfig` (requires ``num_layers``) or a
            sequence with one config per decoder layer. All configs must share
            ``model_dim``.
        num_layers: Number of decoder layers when ``config`` is a single config. For a
            sequence it is optional and, when given, must match its length.
        final_norm: ``True`` appends the normalization selected by the last config's
            ``norm_type``; ``False``/``None`` appends nothing; an ``nn.Module`` is used
            as-is. Defaults to ``True``.
        gradient_checkpointing: Forwarded to :class:`Stack`.
        engram_config: Shared configuration for every inserted Engram block. Required
            when ``engram_layers`` is non-empty.
        engram_layers: Decoder-layer indices after which an Engram block is inserted.
            A single int is accepted. Indices refer to decoder layers, not Stack
            positions. An Engram may not be inserted between stateful residual layers.

    Returns:
        Stack: Ready-to-run stack. ``stack.alloc_cache()`` builds the KV cache for its
        decoder layers.

    Raises:
        TypeError: If a config, ``engram_config`` or an index has the wrong type.
        ValueError: If layer counts are inconsistent, an index is out of range or
            duplicated, Engram arguments are incomplete, or an Engram would split a
            stateful residual topology.
    '''
    configs = _resolve_layer_configs(config, num_layers)
    layer_indices = _resolve_engram_layers(engram_layers, engram_config, len(configs))

    if engram_config is not None:
        engram_config.validate()
        if engram_config.hidden_size != configs[0].model_dim:
            raise ValueError(
                f'engram_config.hidden_size={engram_config.hidden_size} does not match '
                f'the decoder model_dim={configs[0].model_dim}.'
            )
        for index in layer_indices:
            cfg = configs[index]
            if is_residual_topology(cfg.residual):
                raise ValueError(
                    f'Engram cannot be inserted after decoder layer {index} '
                    f'(residual={cfg.residual!r}): stateful residuals must stay consecutive '
                    'in Stack. Place Engram after a stateless layer and keep the stateful '
                    'layers adjacent.'
                )

    if final_norm is True:
        final_norm_module = build_norm(configs[-1].norm_type, configs[0].model_dim)
    elif final_norm is False or final_norm is None:
        final_norm_module = None
    elif isinstance(final_norm, nn.Module):
        final_norm_module = final_norm
    else:
        raise TypeError(
            'final_norm must be True, False, None or an nn.Module, '
            f'got {type(final_norm).__name__}.'
        )

    engram_set = set(layer_indices)
    layers = []
    for index, cfg in enumerate(configs):
        layers.append(DecoderLayer(config=cfg, idx=index))
        if index in engram_set:
            layers.append(Engram(engram_config))
    return Stack(
        layers,
        final_norm=final_norm_module,
        gradient_checkpointing=gradient_checkpointing,
    )
