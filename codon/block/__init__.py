from .attention import AttentionOutput, MultiHeadAttention, MultiHeadAttentionKEV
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
# int8 / QAT 的实现已迁到 `codon.qat`；这里保留 `codon.block.*` 的旧路径，
# 方便既有模型代码与脚本不改 import。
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
from .moe import Expert, MoE, MoEInfo, MoEOutput
from .pixelshuffle import PixelShuffleUpSample, UnPixelShuffleDownSample
from .transformer import (
    TransformerDecoderOutput,
    TransformerDenseDecoder,
    TransformerMoEDecoder,
    _TransformerDecoder,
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
    # int8 / QAT（实现在 codon.qat，这里转发以兼容旧路径）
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
    # pixelshuffle
    'PixelShuffleUpSample',
    'UnPixelShuffleDownSample',
    # transformer
    '_TransformerDecoder',
    'TransformerDecoderOutput',
    'TransformerDenseDecoder',
    'TransformerMoEDecoder',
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
