'''
Registries and builders that turn a :class:`DecoderLayerConfig`
into PyTorch modules.

The config class (``DecoderLayerConfig``) lives in
:mod:`codon.block.transformer.config`; this module holds the construction
logic so the config module stays free of torch imports.  A new attention /
feed-forward / normalization / residual building
block only needs to be registered once here (``register_*``) and can then be
selected by name from the config.

Factories read the resolved names and kwargs from the config:
``factory(config)`` for attention / feed-forward, ``factory(model_dim)`` for
normalization and ``factory(config)`` for residual (returning a function).
'''
from typing import Any, Callable, Dict, Optional
import torch
import torch.nn as nn

from .config import DecoderLayerConfig
from codon.block.attention import (
    BasicLinearAttention,
    GatedDeltaAttention,
    KimiDeltaAttention,
    MultiHeadAttention,
    MultiHeadAttentionKEV,
    MultiHeadAttentionLegacy,
)
from codon.block.fourier import MultiHeadFourier
from codon.block.mlp import MLP
from codon.block.moe import MoE, ParallelMoE
from codon.block.norm import RMSNorm, LayerNorm
from .residuals import AttnResTopology, HyperTopology


_ATTENTION_REGISTRY: Dict[str, Callable] = {}
_FFN_REGISTRY: Dict[str, Callable] = {}
_NORM_REGISTRY: Dict[str, Callable] = {}
_RESIDUAL_REGISTRY: Dict[str, Callable] = {}
_RESIDUAL_TOPOLOGY_REGISTRY: Dict[str, Callable] = {}


def _register(registry: Dict[str, Callable], name: str, factory: Optional[Callable]):
    key = str(name).lower()
    if factory is None:
        def _decorator(fn: Callable) -> Callable:
            registry[key] = fn
            return fn
        return _decorator
    registry[key] = factory
    return factory


def _plain_kwargs(value: Any) -> Dict[str, Any]:
    '''Return config kwargs as a plain dict (BasicConfig nodes recurse to dicts).'''
    if value is None:
        return {}
    if hasattr(value, 'to_dict'):
        return dict(value.to_dict())
    return dict(value)


def register_attention(name: str, factory: Optional[Callable] = None):
    '''Register an attention factory ``factory(config) -> nn.Module``.'''
    return _register(_ATTENTION_REGISTRY, name, factory)


def register_ffn(name: str, factory: Optional[Callable] = None):
    '''Register a feed-forward factory ``factory(config) -> nn.Module``.'''
    return _register(_FFN_REGISTRY, name, factory)


def register_norm(name: str, factory: Optional[Callable] = None):
    '''Register a normalization factory ``factory(model_dim) -> nn.Module``.'''
    return _register(_NORM_REGISTRY, name, factory)


def register_residual(name: str, factory: Optional[Callable] = None):
    '''
    Register a residual factory ``factory(config) -> fn(residual, update, scale)``.

    ``fn`` must return the new hidden states.  ``'parallel'`` is reserved for
    the parallel-residual topology (single residual add after adding the
    attention and feed-forward updates).
    '''
    return _register(_RESIDUAL_REGISTRY, name, factory)


def register_residual_topology(name: str, factory: Optional[Callable] = None):
    '''
    Register a stateful residual topology ``factory(config) -> ResidualTopology``.

    A topology manages a cross-layer residual state (for example Hyper-Connections
    streams or Attention-Residuals blocks) while the per-layer parameters live on
    the layer modules built by the decoder.
    '''
    return _register(_RESIDUAL_TOPOLOGY_REGISTRY, name, factory)


def is_residual_topology(name: str) -> bool:
    '''Whether ``name`` is a registered stateful residual topology.'''
    return str(name).lower() in _RESIDUAL_TOPOLOGY_REGISTRY


def build_residual_topology(config: DecoderLayerConfig):
    '''
    Build the residual topology for ``config.residual``.

    Returns ``None`` when the residual is a local residual function (``'add'``,
    a custom residual, or ``'parallel'``) instead of a stateful topology.
    '''
    key = str(config.residual).lower()
    factory = _RESIDUAL_TOPOLOGY_REGISTRY.get(key)
    if factory is None:
        return None
    return factory(config)


def build_attention(config: DecoderLayerConfig) -> nn.Module:
    key = str(config.attn).lower()
    factory = _ATTENTION_REGISTRY.get(key)
    if factory is None:
        raise ValueError(
            f"Unsupported attn_type: {config.attn}. "
            f"Registered types: {', '.join(repr(k) for k in sorted(_ATTENTION_REGISTRY))}."
        )
    return factory(config)


def build_ffn(config: DecoderLayerConfig) -> Optional[nn.Module]:
    if config.ffn is None:
        return None
    key = str(config.ffn).lower()
    factory = _FFN_REGISTRY.get(key)
    if factory is None:
        raise ValueError(
            f"Unsupported ffn kind: {config.ffn}. "
            f"Registered kinds: {', '.join(repr(k) for k in sorted(_FFN_REGISTRY))}."
        )
    return factory(config)


def build_norm(norm_type: str, model_dim: int) -> nn.Module:
    key = str(norm_type).lower()
    factory = _NORM_REGISTRY.get(key)
    if factory is None:
        raise ValueError(
            f"Unsupported norm_type: {norm_type}. "
            f"Registered types: {', '.join(repr(k) for k in sorted(_NORM_REGISTRY))}."
        )
    return factory(model_dim)


def build_residual(residual: str, config: Optional[DecoderLayerConfig] = None) -> Callable:
    key = str(residual).lower()
    factory = _RESIDUAL_REGISTRY.get(key)
    if factory is None:
        raise ValueError(
            f"Unsupported residual: {residual}. "
            f"Registered residuals: {', '.join(repr(k) for k in sorted(_RESIDUAL_REGISTRY))}."
        )
    return factory(config)


def _build_mha(config: DecoderLayerConfig) -> nn.Module:
    kwargs = {
        'hidden_size': config.model_dim,
        'num_heads': config.num_heads,
        'num_kv_heads': config.num_kv_heads,
        'use_qk_norm': True,
        'use_gate': False,
        'dropout': config.dropout,
        'is_causal': True,
        'bias': False,
        'fuse_qkv': False,
        'use_triton': False,
    }
    kwargs.update(_plain_kwargs(config.attn_kwargs))
    return MultiHeadAttention(**kwargs)


def _build_fourier(config: DecoderLayerConfig) -> nn.Module:
    kwargs = {
        'hidden_size': config.model_dim,
        'num_heads': config.num_heads,
    }
    kwargs.update(_plain_kwargs(config.attn_kwargs))
    return MultiHeadFourier(**kwargs)


def _build_linear(config: DecoderLayerConfig) -> nn.Module:
    kwargs = {
        'hidden_size': config.model_dim,
        'num_heads': config.num_heads,
        'num_kv_heads': config.num_kv_heads,
        'dropout': config.dropout,
        'bias': False,
    }
    kwargs.update(_plain_kwargs(config.attn_kwargs))
    return BasicLinearAttention(**kwargs)


def _build_gdn(config: DecoderLayerConfig) -> nn.Module:
    kwargs = {
        'hidden_size': config.model_dim,
        'num_heads': config.num_heads,
        'dropout': config.dropout,
        'bias': False,
    }
    kwargs.update(_plain_kwargs(config.attn_kwargs))
    return GatedDeltaAttention(**kwargs)


def _build_kda(config: DecoderLayerConfig) -> nn.Module:
    kwargs = {
        'hidden_size': config.model_dim,
        'num_heads': config.num_heads,
        'dropout': config.dropout,
        'bias': False,
    }
    kwargs.update(_plain_kwargs(config.attn_kwargs))
    return KimiDeltaAttention(**kwargs)


def _build_mha_legacy(config: DecoderLayerConfig) -> nn.Module:
    kwargs = {
        'hidden_size': config.model_dim,
        'num_heads': config.num_heads,
        'num_kv_heads': config.num_kv_heads,
        'use_qk_norm': True,
        'use_gate': False,
        'dropout': config.dropout,
        'bias': False,
        'is_causal': True,
        'use_triton': False,
    }
    kwargs.update(_plain_kwargs(config.attn_kwargs))
    return MultiHeadAttentionLegacy(**kwargs)


def _build_kev(config: DecoderLayerConfig) -> nn.Module:
    kwargs = {
        'hidden_size': config.model_dim,
        'num_heads': config.num_heads,
        'num_kv_heads': config.num_kv_heads,
        'use_qk_norm': True,
        'use_gate': False,
        'dropout': config.dropout,
        'bias': False,
        'is_causal': True,
    }
    kwargs.update(_plain_kwargs(config.attn_kwargs))
    return MultiHeadAttentionKEV(**kwargs)


def _mlp_builder(use_gate_default: bool):
    def _factory(config: DecoderLayerConfig) -> nn.Module:
        kwargs = _plain_kwargs(config.ffn_kwargs)
        ratio = kwargs.pop('mlp_ratio', 4.0)
        hidden = kwargs.pop('hidden_features', None)
        if hidden is None:
            hidden = int(config.model_dim * ratio)
        kwargs.setdefault('bias', False)
        kwargs.setdefault('use_gate', use_gate_default)
        kwargs.setdefault('dropout', config.dropout)
        kwargs.setdefault('act_layer', 'silu')
        return MLP(
            in_features=config.model_dim,
            hidden_features=hidden,
            out_features=config.model_dim,
            **kwargs,
        )
    return _factory


def _build_swiglu(config: DecoderLayerConfig) -> nn.Module:
    kwargs = _plain_kwargs(config.ffn_kwargs)
    ratio = kwargs.pop('mlp_ratio', None)
    hidden = kwargs.pop('hidden_features', None)
    if hidden is None and ratio is not None:
        hidden = int(config.model_dim * ratio)
    kwargs.setdefault('bias', False)
    kwargs.setdefault('dropout', config.dropout)
    return MLP.SwiGLU(
        config.model_dim,
        hidden_features=hidden,
        out_features=config.model_dim,
        **kwargs,
    )


def _build_moe(config: DecoderLayerConfig) -> nn.Module:
    kwargs = _plain_kwargs(config.ffn_kwargs)
    ratio = kwargs.pop('mlp_ratio', None)
    hidden = kwargs.pop('hidden_features', None)
    if hidden is None and ratio is not None:
        hidden = int(config.model_dim * ratio)
    kwargs.pop('model_dim', None)
    ep_group = kwargs.pop('ep_group', None)
    kwargs.setdefault('top_k', 2)
    kwargs.setdefault('num_experts', 8)
    kwargs.setdefault('use_swiglu', False)
    kwargs.setdefault('bias', True)
    kwargs.setdefault('dropout', 0.1)
    module = MoE(model_dim=config.model_dim, hidden_features=hidden, **kwargs)
    if ep_group is not None:
        module = ParallelMoE.from_moe(module, ep_group=ep_group)
    return module


def _residual_add(config: Optional[DecoderLayerConfig]):
    def _add(residual: torch.Tensor, update: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        if scale == 1.0:
            return residual + update
        return residual + update * scale
    return _add


def _build_hyper_topology(config: DecoderLayerConfig):
    kwargs = _plain_kwargs(config.residual_kwargs)
    allowed = {'num_streams', 'dynamic', 'tanh', 'alpha_scale', 'beta_scale', 'dropout'}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise ValueError(
            f"Unsupported residual_kwargs for {config.residual!r}: {', '.join(unknown)}. "
            f"Supported: {', '.join(sorted(allowed))}."
        )
    return HyperTopology(num_streams=kwargs.get('num_streams', 4))


def _build_attn_res_topology(config: DecoderLayerConfig):
    kwargs = _plain_kwargs(config.residual_kwargs)
    allowed = {'block_size'}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise ValueError(
            f"Unsupported residual_kwargs for {config.residual!r}: {', '.join(unknown)}. "
            f"Supported: {', '.join(sorted(allowed))}."
        )
    return AttnResTopology(block_size=kwargs.get('block_size', 1))


register_attention('mha', _build_mha)
register_attention('multihead', _build_mha)
register_attention('fourier', _build_fourier)
register_attention('mhf', _build_fourier)
register_attention('linear', _build_linear)
register_attention('basic_linear', _build_linear)
register_attention('gdn', _build_gdn)
register_attention('gated_delta', _build_gdn)
register_attention('kda', _build_kda)
register_attention('kimi_delta', _build_kda)
register_attention('legacy', _build_mha_legacy)
register_attention('mha_legacy', _build_mha_legacy)
register_attention('kev', _build_kev)
register_attention('mha_kev', _build_kev)
register_ffn('mlp', _mlp_builder(use_gate_default=False))
register_ffn('gated', _mlp_builder(use_gate_default=True))
register_ffn('swiglu', _build_swiglu)
register_ffn('moe', _build_moe)
register_norm('rmsnorm', RMSNorm)
register_norm('layernorm', LayerNorm)
register_norm('nonorm', lambda dim: nn.Identity())
register_norm('none', lambda dim: nn.Identity())
register_residual('add', _residual_add)
register_residual_topology('hyper', _build_hyper_topology)
register_residual_topology('hc', _build_hyper_topology)
register_residual_topology('attn_res', _build_attn_res_topology)
register_residual_topology('attnres', _build_attn_res_topology)


__all__ = [
    'register_attention',
    'register_ffn',
    'register_norm',
    'register_residual',
    'register_residual_topology',
    'build_attention',
    'build_ffn',
    'build_norm',
    'build_residual',
    'build_residual_topology',
    'is_residual_topology',
]
