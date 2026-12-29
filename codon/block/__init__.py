"""Public block API, loaded by component family."""

from typing import TYPE_CHECKING
from codon._lazy import lazy_exports as _lazy_exports

if TYPE_CHECKING:
    from .attention import (
        AttentionOutput as AttentionOutput,
        GatedDeltaAttention as GatedDeltaAttention,
        KimiDeltaAttention as KimiDeltaAttention,
        MultiHeadAttention as MultiHeadAttention,
        MultiHeadAttentionKEV as MultiHeadAttentionKEV,
    )
    from .attention_residuals import (
        AttnResMixer as AttnResMixer,
        AttnResState as AttnResState,
        AttnResOutput as AttnResOutput,
        AttnResWrapper as AttnResWrapper,
    )
    from .value_residual import (
        ValueResidualGate as ValueResidualGate,
        ValueResidualState as ValueResidualState,
    )
    from .hyper_connections import (
        HyperConnection as HyperConnection,
        HyperConnectionBlock as HyperConnectionBlock,
        HyperConnectionOutput as HyperConnectionOutput,
    )
    from .codebook import (
        LookupFreeQuantization as LookupFreeQuantization,
        LookupFreeQuantizationOutput as LookupFreeQuantizationOutput,
        VectorQuantize as VectorQuantize,
    )
    from .conv import (
        CausalConv as CausalConv,
        CausalConvState as CausalConvState,
        CausalConvTranspose as CausalConvTranspose,
        CausalConvTransposeState as CausalConvTransposeState,
        ConvBlock as ConvBlock,
        DepthwiseSeparableConv as DepthwiseSeparableConv,
        ResBasicBlock as ResBasicBlock,
        SEBlock as SEBlock,
        SERes2Block as SERes2Block,
        SERes2NetBlock as SERes2NetBlock,
        calculate_causal_layer as calculate_causal_layer,
    )
    from .vae import (
        TinyImageVAE as TinyImageVAE,
        ImagePosterior as ImagePosterior,
        SpeakerEmbedder as SpeakerEmbedder,
        NearestCausalUpsample as NearestCausalUpsample,
        align_reconstruction as align_reconstruction,
        audio_vae_configs as audio_vae_configs,
        CausalAudioDecoderState as CausalAudioDecoderState,
        CausalAudioEncoderState as CausalAudioEncoderState,
        CausalAudioVAE as CausalAudioVAE,
        CausalAudioVAEDecoder as CausalAudioVAEDecoder,
        CausalAudioVAEEncoder as CausalAudioVAEEncoder,
        CausalAudioVAEOutput as CausalAudioVAEOutput,
        CausalAudioVAEState as CausalAudioVAEState,
        CausalResidualBlock as CausalResidualBlock,
        CausalSelfAttention as CausalSelfAttention,
        CausalTransformerBlock as CausalTransformerBlock,
        CausalUpsampleBlock as CausalUpsampleBlock,
        CausalUpsampleState as CausalUpsampleState,
        DEFAULT_DECODER_CONFIG as DEFAULT_DECODER_CONFIG,
        DEFAULT_ENCODER_CONFIG as DEFAULT_ENCODER_CONFIG,
        SwiGLUFFN as SwiGLUFFN,
        count_parameters as count_parameters,
    )
    from .pooling import AttentiveStatisticsPooling as AttentiveStatisticsPooling
    from .embedding import (
        BasicEmbedding as BasicEmbedding,
        BasicRotaryEmbedding as BasicRotaryEmbedding,
        FourierRotaryEmbedding as FourierRotaryEmbedding,
        InterleavedRotaryEmbedding as InterleavedRotaryEmbedding,
        RotaryEmbedding as RotaryEmbedding,
        SinusoidalEmbedding as SinusoidalEmbedding,
        TimestepEmbedding as TimestepEmbedding,
        TimestepMLPEmbedding as TimestepMLPEmbedding,
        TimestepSinusoidalEmbedding as TimestepSinusoidalEmbedding,
        fope_sigma as fope_sigma,
    )
    from .film import FiLM as FiLM, FiLMOutput as FiLMOutput
    from .fusion import (
        CompactMultimodalPooling as CompactMultimodalPooling,
        DiffusionMapsFusion as DiffusionMapsFusion,
        GatedMultimodalUnit as GatedMultimodalUnit,
        LowRankFusion as LowRankFusion,
    )
    from .lora import (
        BasicLoRA as BasicLoRA,
        Conv1dLoRA as Conv1dLoRA,
        Conv2dLoRA as Conv2dLoRA,
        EmbeddingLoRA as EmbeddingLoRA,
        LinearLoRA as LinearLoRA,
    )
    from .mlp import MLP as MLP, MLPMixer as MLPMixer, SMLP as SMLP, ResMLP as ResMLP

    # The int8 / QAT implementations have moved to `codon.qat`; the old `codon.block.*` paths are kept here
    # so existing model code and scripts do not need to change their imports.
    from codon.qat import (
        Int8Linear as Int8Linear,
        QATPolicy as QATPolicy,
        apply_int8_qat as apply_int8_qat,
        apply_int8_qat_by_name as apply_int8_qat_by_name,
        export_int8_weight as export_int8_weight,
        fused_gate_up as fused_gate_up,
        int8_fast_path_enabled as int8_fast_path_enabled,
        int8_pair_enabled as int8_pair_enabled,
        qat_summary as qat_summary,
    )
    from .moe import (
        Expert as Expert,
        MoE as MoE,
        MoEInfo as MoEInfo,
        MoEOutput as MoEOutput,
        ParallelExpert as ParallelExpert,
        ParallelMoE as ParallelMoE,
    )
    from .pixelshuffle import (
        PixelShuffleUpSample as PixelShuffleUpSample,
        UnPixelShuffleDownSample as UnPixelShuffleDownSample,
    )
    from .transformer import (
        DecoderLayer as DecoderLayer,
        DecoderLayerConfig as DecoderLayerConfig,
        EncoderLayer as EncoderLayer,
        EncoderConfig as EncoderConfig,
        TransformerDecoderOutput as TransformerDecoderOutput,
        TransformerDenseDecoder as TransformerDenseDecoder,
        TransformerEncoder as TransformerEncoder,
        TransformerEncoderOutput as TransformerEncoderOutput,
        TransformerMoEDecoder as TransformerMoEDecoder,
        ResidualTopology as ResidualTopology,
        StreamResidualState as StreamResidualState,
        HyperTopology as HyperTopology,
        AttnResTopology as AttnResTopology,
        build_decoder_stack as build_decoder_stack,
        build_attention as build_attention,
        build_ffn as build_ffn,
        build_norm as build_norm,
        build_residual as build_residual,
        build_residual_topology as build_residual_topology,
        is_residual_topology as is_residual_topology,
        register_attention as register_attention,
        register_ffn as register_ffn,
        register_norm as register_norm,
        register_residual as register_residual,
        register_residual_topology as register_residual_topology,
    )
    from .stack import Stack as Stack, StackOutput as StackOutput
    from .manifold import (
        MainfoldLoss as MainfoldLoss,
        BasicManifoldLinear as BasicManifoldLinear,
        RiemannianManifoldLinear as RiemannianManifoldLinear,
        BasicManifoldConv2d as BasicManifoldConv2d,
        RiemannianManifoldConv2d as RiemannianManifoldConv2d,
    )
    from .fourier import MultiHeadFourier as MultiHeadFourier
    from .adanorm import AdaLayerNorm as AdaLayerNorm
    from .ffn import DenseFFN as DenseFFN, MoEFFN as MoEFFN
    from .diffusion import (
        ConditionEmbedder as ConditionEmbedder,
        DiTBlock as DiTBlock,
        FinalLayer as FinalLayer,
        MMDiTBlock as MMDiTBlock,
        MMDiTList as MMDiTList,
    )
    from .engram import (
        Engram as Engram,
        EngramConfig as EngramConfig,
        EngramOutput as EngramOutput,
        EngramState as EngramState,
        EngramStepOutput as EngramStepOutput,
        HostPrefetch as HostPrefetch,
    )
    from .norm import RMSNorm as RMSNorm, LayerNorm as LayerNorm

_EXPORTS = {
    ".attention": (
        "AttentionOutput",
        "GatedDeltaAttention",
        "KimiDeltaAttention",
        "MultiHeadAttention",
        "MultiHeadAttentionKEV",
    ),
    ".attention_residuals": ("AttnResState", "AttnResOutput", "AttnResWrapper", "AttnResMixer"),
    ".value_residual": ("ValueResidualGate", "ValueResidualState"),
    ".hyper_connections": ("HyperConnection", "HyperConnectionBlock", "HyperConnectionOutput"),
    ".codebook": ("LookupFreeQuantization", "LookupFreeQuantizationOutput", "VectorQuantize"),
    ".conv": (
        "CausalConv",
        "CausalConvState",
        "CausalConvTranspose",
        "CausalConvTransposeState",
        "ConvBlock",
        "DepthwiseSeparableConv",
        "ResBasicBlock",
        "SEBlock",
        "SERes2Block",
        "SERes2NetBlock",
        "calculate_causal_layer",
    ),
    ".vae": (
        "CausalAudioDecoderState",
        "CausalAudioEncoderState",
        "TinyImageVAE",
        "ImagePosterior",
        "SpeakerEmbedder",
        "NearestCausalUpsample",
        "align_reconstruction",
        "audio_vae_configs",
        "CausalAudioVAE",
        "CausalAudioVAEDecoder",
        "CausalAudioVAEEncoder",
        "CausalAudioVAEOutput",
        "CausalAudioVAEState",
        "CausalResidualBlock",
        "CausalUpsampleBlock",
        "CausalUpsampleState",
        "CausalSelfAttention",
        "CausalTransformerBlock",
        "DEFAULT_DECODER_CONFIG",
        "DEFAULT_ENCODER_CONFIG",
        "SwiGLUFFN",
        "count_parameters",
    ),
    ".pooling": ("AttentiveStatisticsPooling",),
    ".embedding": (
        "BasicEmbedding",
        "BasicRotaryEmbedding",
        "FourierRotaryEmbedding",
        "InterleavedRotaryEmbedding",
        "RotaryEmbedding",
        "SinusoidalEmbedding",
        "TimestepEmbedding",
        "TimestepMLPEmbedding",
        "TimestepSinusoidalEmbedding",
        "fope_sigma",
    ),
    ".film": ("FiLM", "FiLMOutput"),
    ".fusion": (
        "CompactMultimodalPooling",
        "DiffusionMapsFusion",
        "GatedMultimodalUnit",
        "LowRankFusion",
    ),
    ".lora": ("BasicLoRA", "Conv1dLoRA", "Conv2dLoRA", "EmbeddingLoRA", "LinearLoRA"),
    ".mlp": ("MLP", "MLPMixer", "SMLP", "ResMLP"),
    "codon.qat": (
        "Int8Linear",
        "QATPolicy",
        "apply_int8_qat",
        "apply_int8_qat_by_name",
        "export_int8_weight",
        "fused_gate_up",
        "int8_fast_path_enabled",
        "int8_pair_enabled",
        "qat_summary",
    ),
    ".moe": ("Expert", "MoE", "MoEInfo", "MoEOutput", "ParallelExpert", "ParallelMoE"),
    ".pixelshuffle": ("PixelShuffleUpSample", "UnPixelShuffleDownSample"),
    ".transformer": (
        "DecoderLayer",
        "EncoderLayer",
        "TransformerDecoderOutput",
        "TransformerDenseDecoder",
        "TransformerEncoder",
        "TransformerEncoderOutput",
        "TransformerMoEDecoder",
        "ResidualTopology",
        "StreamResidualState",
        "HyperTopology",
        "AttnResTopology",
        "build_decoder_stack",
        "DecoderLayerConfig",
        "EncoderConfig",
        "build_attention",
        "build_ffn",
        "build_norm",
        "build_residual",
        "build_residual_topology",
        "is_residual_topology",
        "register_attention",
        "register_ffn",
        "register_norm",
        "register_residual",
        "register_residual_topology",
    ),
    ".stack": ("Stack", "StackOutput"),
    ".manifold": (
        "MainfoldLoss",
        "BasicManifoldLinear",
        "RiemannianManifoldLinear",
        "BasicManifoldConv2d",
        "RiemannianManifoldConv2d",
    ),
    ".fourier": ("MultiHeadFourier",),
    ".adanorm": ("AdaLayerNorm",),
    ".ffn": ("DenseFFN", "MoEFFN"),
    ".diffusion": ("ConditionEmbedder", "DiTBlock", "FinalLayer", "MMDiTBlock", "MMDiTList"),
    ".engram": (
        "Engram",
        "EngramConfig",
        "EngramOutput",
        "EngramState",
        "EngramStepOutput",
        "HostPrefetch",
    ),
    ".norm": ("RMSNorm", "LayerNorm"),
}

__all__ = [name for names in _EXPORTS.values() for name in names]
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
