"""Compatibility wrapper for the parameterized causal audio VAE.

The implementation lives in :mod:`codon.block.vae` (model wrapper, encoder /
decoder, streaming states) and the causal building blocks in
``codon.block.conv`` / ``codon.block.vae``. This module keeps the original
tensor-in / tensor-out research API so the existing exact-budget verification
and streaming tests keep working.
"""

from __future__ import annotations

from typing import Optional

import torch

from codon import BasicModel
from codon.block.norm import LayerNorm
from codon.block.vae import (
    NearestCausalUpsample,
    align_reconstruction,
    CausalAudioDecoderState,
    CausalAudioEncoderState,
    CausalAudioVAE as _CausalAudioVAE,
    CausalAudioVAEDecoder,
    CausalAudioVAEEncoder,
    CausalAudioVAEOutput,
    CausalAudioVAEState,
    CausalResidualBlock,
    CausalSelfAttention,
    CausalTransformerBlock,
    CausalUpsampleBlock,
    CausalUpsampleState,
    SwiGLUFFN,
    count_parameters,
)

try:  # support both ``import research.model`` and script execution
    from .params import DEFAULT_DECODER_CONFIG, DEFAULT_ENCODER_CONFIG
except ImportError:  # pragma: no cover
    from params import DEFAULT_DECODER_CONFIG, DEFAULT_ENCODER_CONFIG


class ChannelLayerNorm(BasicModel):
    """Channel-first adapter around :class:`codon.block.norm.LayerNorm`."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = LayerNorm(channels, eps=eps, channel_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class CausalAudioVAE(_CausalAudioVAE):
    """Research API adapter returning tensors instead of output objects."""

    def encode(
        self,
        audio: torch.Tensor,
        state: Optional[CausalAudioEncoderState] = None,
    ) -> torch.Tensor:
        return self._project(self.encoder(audio, state=state))

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.decode(
            self.encode(x), target_length=x.shape[-1]
        )

    def forward_chunk(
        self,
        audio: torch.Tensor,
        state: CausalAudioVAEState,
    ) -> torch.Tensor:
        if not isinstance(state, CausalAudioVAEState):
            raise TypeError(
                f"state must be CausalAudioVAEState, got {type(state).__name__}"
            )
        latent = self.encode_chunk(audio, state.encoder)
        return self.decode_chunk(latent, state.decoder)


__all__ = [
    "CausalAudioVAE",
    "CausalAudioVAEState",
    "CausalAudioVAEOutput",
    "CausalAudioVAEDecoder",
    "CausalAudioDecoderState",
    "CausalAudioVAEEncoder",
    "CausalAudioEncoderState",
    "CausalResidualBlock",
    "CausalUpsampleBlock",
    "CausalUpsampleState",
    "CausalSelfAttention",
    "CausalTransformerBlock",
    "SwiGLUFFN",
    "ChannelLayerNorm",
    "DEFAULT_ENCODER_CONFIG",
    "DEFAULT_DECODER_CONFIG",
    "align_reconstruction",
    "count_parameters",
]
