from .attention import (
    AttentionOutput,
    GatedDeltaAttention,
    KimiDeltaAttention,
    MultiHeadAttention,
    MultiHeadAttentionKEV,
)
from .attention_residuals import AttnResState, AttnResOutput, AttnResWrapper
from .value_residual import ValueResidualGate, ValueResidualState
from .hyper_connections import HyperConnection, HyperConnectionBlock, HyperConnectionOutput
from .codebook import LookupFreeQuantization, LookupFreeQuantizationOutput
from .conv import (
    CausalConv1d,
    ConvBlock,
    DepthwiseSeparableConv,
    ResBasicBlock,
    SEBlock,
    calculate_causal_layer,
)
from .embedding import (
    BasicEmbedding,
    BasicRotaryEmbedding,
    FourierRotaryEmbedding,
    InterleavedRotaryEmbedding,
    RotaryEmbedding,
    SinusoidalEmbedding,
    fope_sigma,
)
from .film import FiLM, FiLMOutput
from .fusion import (
    CompactMultimodalPooling,
    DiffusionMapsFusion,
    GatedMultimodalUnit,
    LowRankFusion,
)
from .lora import BasicLoRA, Conv1dLoRA, Conv2dLoRA, EmbeddingLoRA, LinearLoRA
from .mlp import MLP, MLPMixer, SMLP, ResMLP
# The int8 / QAT implementations have moved to `codon.qat`; the old `codon.block.*` paths are kept here
# so existing model code and scripts do not need to change their imports.
from codon.qat import (
    Int8Linear,
    QATPolicy,
    apply_int8_qat,
    apply_int8_qat_by_name,
    export_int8_weight,
    fused_gate_up,
    int8_fast_path_enabled,
    int8_pair_enabled,
    qat_summary,
)
from .moe import Expert, MoE, MoEInfo, MoEOutput, ParallelExpert, ParallelMoE
from .pixelshuffle import PixelShuffleUpSample, UnPixelShuffleDownSample
from .transformer import (
    DecoderLayer,
    EncoderLayer,
    TransformerDecoderOutput,
    TransformerDenseDecoder,
    TransformerEncoder,
    TransformerEncoderOutput,
    TransformerMoEDecoder,
    _TransformerDecoder,
    build_attention,
    build_ffn,
    build_norm,
    build_residual,
    register_attention,
    register_ffn,
    register_norm,
    register_residual,
)
from codon.config import (
    DecoderLayerConfig,
)
from .manifold import (
    MainfoldLoss,
    BasicManifoldLinear, RiemannianManifoldLinear,
    BasicManifoldConv2d, RiemannianManifoldConv2d
)
from .fourier import MultiHeadFourier
from .adanorm import AdaLayerNorm
from .ffn import DenseFFN, MoEFFN
from .engram import (
    Engram,
    EngramConfig,
    EngramOutput,
    EngramState,
    EngramStepOutput,
    HostPrefetch,
)

__all__ = [
    # attention
    'AttentionOutput',
    'GatedDeltaAttention',
    'KimiDeltaAttention',
    'MultiHeadAttention',
    'MultiHeadAttentionKEV',
    # attention_residuals
    'AttnResState',
    'AttnResOutput',
    'AttnResWrapper',
    # value_residual
    'ValueResidualGate',
    'ValueResidualState',
    # hyper_connections
    'HyperConnection',
    'HyperConnectionBlock',
    'HyperConnectionOutput',
    # codebook
    'LookupFreeQuantization',
    'LookupFreeQuantizationOutput',
    # conv
    'CausalConv1d',
    'ConvBlock',
    'DepthwiseSeparableConv',
    'ResBasicBlock',
    'SEBlock',
    'calculate_causal_layer',
    # embedding
    'BasicEmbedding',
    'BasicRotaryEmbedding',
    'FourierRotaryEmbedding',
    'InterleavedRotaryEmbedding',
    'RotaryEmbedding',
    'SinusoidalEmbedding',
    # embedding helper
    'fope_sigma',
    # film
    'FiLM',
    'FiLMOutput',
    # fusion
    'CompactMultimodalPooling',
    'DiffusionMapsFusion',
    'GatedMultimodalUnit',
    'LowRankFusion',
    # lora
    'BasicLoRA',
    'Conv1dLoRA',
    'Conv2dLoRA',
    'EmbeddingLoRA',
    'LinearLoRA',
    # mlp
    'MLP',
    'MLPMixer',
    'SMLP',
    'ResMLP',
    # int8 / QAT (implemented in codon.qat, forwarded here for old import paths)
    'Int8Linear',
    'QATPolicy',
    'apply_int8_qat',
    'apply_int8_qat_by_name',
    'export_int8_weight',
    'fused_gate_up',
    'int8_fast_path_enabled',
    'int8_pair_enabled',
    'qat_summary',
    # moe
    'Expert',
    'MoE',
    'MoEInfo',
    'MoEOutput',
    'ParallelExpert',
    'ParallelMoE',
    # pixelshuffle
    'PixelShuffleUpSample',
    'UnPixelShuffleDownSample',
    # transformer
    'DecoderLayer',
    'EncoderLayer',
    '_TransformerDecoder',
    'TransformerDecoderOutput',
    'TransformerDenseDecoder',
    'TransformerEncoder',
    'TransformerEncoderOutput',
    'TransformerMoEDecoder',
    'DecoderLayerConfig',
    'build_attention',
    'build_ffn',
    'build_norm',
    'build_residual',
    'register_attention',
    'register_ffn',
    'register_norm',
    'register_residual',
    # manifold
    'MainfoldLoss',
    'BasicManifoldLinear',
    'RiemannianManifoldLinear',
    'BasicManifoldConv2d',
    'RiemannianManifoldConv2d',
    # Fourier
    'MultiHeadFourier',
    # adanorm
    'AdaLayerNorm',
    # FFN
    'DenseFFN',
    'MoEFFN',
    # Engram conditional memory
    'Engram',
    'EngramConfig',
    'EngramOutput',
    'EngramState',
    'EngramStepOutput',
    'HostPrefetch',
]
