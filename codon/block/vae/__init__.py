'''Causal audio VAE model, encoder / decoder, and their causal Transformer,
residual and upsampling building blocks.

``from codon.block.vae import X`` and ``from codon.block import X`` both work.
'''

from .image import TinyImageVAE, ImagePosterior
from .speaker import SpeakerEmbedder
from .audio_features import NearestCausalUpsample, align_reconstruction
from .causal_audio_vae import audio_vae_configs
from codon.block.vae.blocks import (
    CausalResidualBlock,
    CausalUpsampleBlock,
    CausalUpsampleState,
)
from codon.block.vae.causal_audio import (
    CausalAudioDecoderState,
    CausalAudioEncoderState,
    CausalAudioVAEDecoder,
    CausalAudioVAEEncoder,
    CausalAudioVAEState,
)
from codon.block.vae.causal_audio_vae import (
    CausalAudioVAE,
    CausalAudioVAEOutput,
    DEFAULT_DECODER_CONFIG,
    DEFAULT_ENCODER_CONFIG,
    count_parameters,
)
from codon.block.vae.transformer import (
    CausalSelfAttention,
    CausalTransformerBlock,
    SwiGLUFFN,
)

__all__ = [
    'CausalAudioDecoderState',
    'CausalAudioEncoderState',
    'TinyImageVAE',
    'ImagePosterior',
    'SpeakerEmbedder',
    'NearestCausalUpsample',
    'align_reconstruction',
    'audio_vae_configs',
    'CausalAudioVAE',
    'CausalAudioVAEDecoder',
    'CausalAudioVAEEncoder',
    'CausalAudioVAEOutput',
    'CausalAudioVAEState',
    'CausalResidualBlock',
    'CausalUpsampleBlock',
    'CausalUpsampleState',
    'CausalSelfAttention',
    'CausalTransformerBlock',
    'DEFAULT_DECODER_CONFIG',
    'DEFAULT_ENCODER_CONFIG',
    'SwiGLUFFN',
    'count_parameters',
]
