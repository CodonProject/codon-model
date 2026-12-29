from typing import Optional
import torch
import torch.nn.functional as F
import math
from typing import ClassVar

from .autoencoder import Autoencoder


class AudioAutoencoder(Autoencoder):
    '''
    Base class for waveform autoencoders.

    Input / output tensors are waveforms of shape ``[B, C, T]``; latents are
    ``[B, latent_dim, T // hop_length]`` for a 1D time axis.

    Reserved metadata (class or instance attributes):
        sample_rate    expected input sample rate (Hz)
        hop_length     input samples per latent frame
        latent_dim / latent_channels / scaling_factor: see ``Autoencoder``

    The base ``preprocess`` validates ``sample_rate`` (when declared) and
    right-pads the waveform to a multiple of ``hop_length`` (when declared).
    '''

    modality: ClassVar[str] = 'audio'
    sample_rate: Optional[int] = None
    hop_length: Optional[int] = None

    def preprocess(
        self,
        audio_data: torch.Tensor,
        sample_rate: Optional[int] = None,
    ) -> torch.Tensor:
        '''
        Validates the sample rate and right-pads the audio to a multiple of ``hop_length``.

        Args:
            audio_data (torch.Tensor): Audio of shape [B, C, T].
            sample_rate (int, optional): Sample rate of the audio; must match
                ``self.sample_rate`` when declared. Defaults to None (treated as
                ``self.sample_rate``).

        Returns:
            torch.Tensor: Audio whose length is a multiple of ``hop_length`` (or the
                input unchanged when ``hop_length`` / ``sample_rate`` are not set).
        '''
        if self.sample_rate is not None:
            if sample_rate is None:
                sample_rate = self.sample_rate
            if sample_rate != self.sample_rate:
                raise ValueError(f'Expected sample_rate={self.sample_rate}, got {sample_rate}')

        hop_length = self.hop_length
        if hop_length:
            length = audio_data.shape[-1]
            right_pad = math.ceil(length / hop_length) * hop_length - length
            if right_pad:
                audio_data = F.pad(audio_data, (0, right_pad))
        return audio_data

    def encode_latent(
        self,
        audio_data: torch.Tensor,
        sample_rate: Optional[int] = None,
    ) -> torch.Tensor:
        '''Preprocess a waveform and return dense latent features of shape [B, latent_channels, T_latent].'''
        padded = self.preprocess(audio_data, sample_rate)
        output = self.encode(padded)
        latent = getattr(output, 'latent', None)
        if latent is None:
            latent = self._extract_latent(output)
        return latent

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        '''Decode dense latent features [B, latent_channels, T_latent] back to a waveform.'''
        reconstructed = self.decode(latent)
        return getattr(reconstructed, 'reconstruction', reconstructed)
