"""Parameter-budget research prototypes for causal audio models."""

from .model import (
    CausalAudioVAEDecoder,
    CausalAudioVAEEncoder,
    CausalAudioVAE,
    count_parameters,
)
from .params import (
    DEFAULT_DECODER_CONFIG,
    DEFAULT_ENCODER_CONFIG,
    decoder_param_count,
    encoder_param_count,
)

__all__ = [
    "CausalAudioVAE",
    "CausalAudioVAEDecoder",
    "CausalAudioVAEEncoder",
    "DEFAULT_DECODER_CONFIG",
    "DEFAULT_ENCODER_CONFIG",
    "count_parameters",
    "decoder_param_count",
    "encoder_param_count",
]
