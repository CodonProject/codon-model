'''DIY Transformer layers (config-driven, plugin-friendly).'''
from .outputs import FlowOutput, TransformerDecoderOutput, TransformerEncoderOutput
from .config import DecoderLayerConfig, EncoderConfig, attention_kwargs_from_legacy
from .base import _TransformerDecoder, DecoderLayer
from .dense import TransformerDenseDecoder
from .moe import TransformerMoEDecoder
from .encoder import EncoderLayer, TransformerEncoder
from .builders import (
    build_attention,
    build_ffn,
    build_norm,
    build_residual,
    register_attention,
    register_ffn,
    register_norm,
    register_residual,
)

__all__ = [
    'FlowOutput',
    'TransformerDecoderOutput',
    'TransformerEncoderOutput',
    'DecoderLayer',
    'EncoderLayer',
    'DecoderLayerConfig',
    'EncoderConfig',
    'attention_kwargs_from_legacy',
    '_TransformerDecoder',
    'TransformerDenseDecoder',
    'TransformerMoEDecoder',
    'TransformerEncoder',
    'build_attention',
    'build_ffn',
    'build_norm',
    'build_residual',
    'register_attention',
    'register_ffn',
    'register_norm',
    'register_residual',
]
