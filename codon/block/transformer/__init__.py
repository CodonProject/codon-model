'''DIY Transformer layers (config-driven, plugin-friendly).'''
from .outputs import FlowOutput, TransformerDecoderOutput, TransformerEncoderOutput
from .config import DecoderLayerConfig, EncoderConfig, attention_kwargs_from_legacy
from .base import _TransformerDecoder, DecoderLayer
from .dense import TransformerDenseDecoder
from .moe import TransformerMoEDecoder
from .encoder import EncoderLayer, TransformerEncoder
from .stack import build_decoder_stack
from .builders import (
    build_attention,
    build_ffn,
    build_norm,
    build_residual,
    build_residual_topology,
    is_residual_topology,
    register_attention,
    register_ffn,
    register_norm,
    register_residual,
    register_residual_topology,
)
from .residuals import (
    AttnResTopology,
    HyperTopology,
    ResidualTopology,
    StreamResidualState,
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
    'build_decoder_stack',
    'build_attention',
    'build_ffn',
    'build_norm',
    'build_residual',
    'build_residual_topology',
    'is_residual_topology',
    'register_attention',
    'register_ffn',
    'register_norm',
    'register_residual',
    'register_residual_topology',
    'StreamResidualState',
    'ResidualTopology',
    'HyperTopology',
    'AttnResTopology',
]
