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
from codon.block.conv.causal import CausalConv
from codon.block.norm import LayerNorm
from codon.block.vae import (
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


def align_reconstruction(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    hop_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align a one-hop-delayed causal reconstruction with its target.

    Encoder latent frame ``j`` ends at input sample ``j * hop_length`` and
    decoder output block ``j`` only depends on latent frames ``<= j``, so
    output block ``j`` reconstructs input block ``j - 1``: the waveform lags
    the input by one hop.  Training losses and SNR must therefore compare
    ``reconstruction[..., hop:]`` against ``target[..., :-hop]`` instead of
    comparing the tensors sample-for-sample at the same index.

    Returns the aligned ``(reconstruction, target)`` pair.  Clips no longer
    than one hop are returned unchanged; mismatched lengths raise ValueError.
    """
    if reconstruction.shape[-1] != target.shape[-1]:
        raise ValueError(
            f"reconstruction length {reconstruction.shape[-1]} does not match "
            f"target length {target.shape[-1]}"
        )
    shift = int(hop_length)
    if shift <= 0 or target.shape[-1] <= shift:
        return reconstruction, target
    return reconstruction[..., shift:], target[..., :-shift]


class ChannelLayerNorm(BasicModel):
    """Channel-first adapter around :class:`codon.block.norm.LayerNorm`."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = LayerNorm(channels, eps=eps, channel_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class NearestCausalUpsample(CausalConv):
    """Zero-order hold followed by a streaming left-padded convolution."""

    def __init__(self, block):
        scale = block.stride
        super().__init__(block.in_channels, block.out_channels, kernel_size=2 * scale,
                         use_res=False, activation=None, dropout=0.0, weight_norm=False)
        self.scale = scale

    def forward(self, x, state=None):
        return super().forward(x.repeat_interleave(self.scale, dim=-1), state=state)


class CausalAudioVAE(_CausalAudioVAE):
    """Research API adapter returning tensors instead of output objects."""

    output_gain = 1.0

    def decode(self, latent, target_length=None, state=None):
        return super().decode(latent, target_length, state) * self.output_gain

    def decode_chunk(self, latent, state, target_length=None):
        return self.decode(latent, target_length=target_length, state=state)

    sphere = False
    latent_noise = 0.0

    def _project(self, z):
        if not self.sphere:
            return z
        unit = torch.nn.functional.normalize(z.float(), dim=1)
        if self.training and self.latent_noise:
            direction = torch.randn_like(unit)
            direction = direction - (direction * unit).sum(1, keepdim=True) * unit
            tangent = torch.nn.functional.normalize(direction, dim=1)
            angle = torch.rand_like(unit[:, :1]) * self.latent_noise
            unit = unit * angle.cos() + tangent * angle.sin()
        return (unit * z.shape[1] ** 0.5).to(z.dtype)

    def encode_chunk(self, audio, state):
        return self.encode(audio, state=state)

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
