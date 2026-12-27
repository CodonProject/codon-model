"""Parameter-budget research prototypes for audio and image models."""

from .speaker import SpeakerAudioVAE, SpeakerEmbedder
from .model import (
    CausalAudioDecoderState,
    CausalAudioEncoderState,
    CausalAudioVAEDecoder,
    CausalAudioVAEEncoder,
    CausalAudioVAE,
    CausalAudioVAEState,
    CausalUpsampleState,
    align_reconstruction,
    count_parameters,
)
from .params import (
    DEFAULT_DECODER_CONFIG,
    DEFAULT_ENCODER_CONFIG,
    decoder_param_count,
    encoder_param_count,
)

__all__ = [
    "SpeakerEmbedder",
    "SpeakerAudioVAE",
    "CausalAudioVAE",
    "CausalAudioVAEState",
    "CausalAudioVAEDecoder",
    "CausalAudioDecoderState",
    "CausalAudioVAEEncoder",
    "CausalAudioEncoderState",
    "CausalUpsampleState",
    "align_reconstruction",
    "DEFAULT_DECODER_CONFIG",
    "DEFAULT_ENCODER_CONFIG",
    "count_parameters",
    "decoder_param_count",
    "encoder_param_count",
]
