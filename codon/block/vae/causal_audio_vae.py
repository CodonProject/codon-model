'''Parameterizable causal waveform autoencoder (encoder + causal decoder).

This is the formalized version of the causal audio VAE research prototype.
The encoder is a causal convolution stem followed by sliding-window causal
Transformer blocks and a linear latent projection; the decoder is a latent
projection followed by causal transposed-convolution upsampling blocks and
causal residual blocks. Every structural dimension is a constructor argument.
The default configuration has 24,000,000 encoder parameters and 18,000,000
decoder parameters (42,000,000 total), matching the research preset, but
nothing is restricted to that preset.

The model follows the :class:`codon.model.types.AudioAutoencoder` contract:
``encode`` returns a :class:`CausalAudioVAEOutput` (an ``AutoencoderOutput``),
``decode`` accepts either that output object or a dense latent tensor, and
``forward`` returns the output with ``reconstruction`` filled and cropped back
to the original waveform length. Streaming chunk inference is available via
``init_state`` / ``encode_chunk`` / ``decode_chunk`` / ``forward_chunk``.
'''

from dataclasses import dataclass
from typing import Dict, Optional, Union
import torch
import torch.nn as nn

from typing import Any, Mapping
from .audio_features import NearestCausalUpsample
from codon.ops.audio import project_sphere

from codon.block.vae.causal_audio import (
    CausalAudioDecoderState,
    CausalAudioEncoderState,
    CausalAudioVAEDecoder,
    CausalAudioVAEEncoder,
    CausalAudioVAEState,
)
from codon.model.types.autoencoder import AutoencoderOutput
from codon.model.types.audio import AudioAutoencoder


DEFAULT_ENCODER_CONFIG: Dict[str, object] = {
    'input_channels': 1,
    'stem_channels': (32, 96, 192),
    'model_dim': 320,
    'num_layers': 14,
    'num_heads': 5,
    'swiglu_hidden': 1312,
    'latent_dim': 96,
    'kernel_size': 7,
    'strides': (4, 4, 4, 5),
    'window_size': 64,
}

DEFAULT_DECODER_CONFIG: Dict[str, object] = {
    'latent_dim': 96,
    'model_dim': 704,
    'up_channels': (704, 576, 480, 320),
    'num_res_blocks': (2, 2, 1, 2),
    'strides': (5, 4, 4, 4),
    'kernel_size': 3,
    'final_kernel_size': 7,
    'output_channels': 1,
    'final_bias': False,
}


# Larger models leave the 16 kHz waveform stages narrow for streaming.
# Entries are (width, depth, FFN width, decoder widths).
_AUDIO_SIZES = {
    "196m": (576, 23, 1888, (1600, 1280, 768, 288)),
    "128m": (512, 18, 1824, (1376, 864, 576, 320)),
    "96m": (448, 17, 1600, (1152, 864, 544, 320)),
    "64m": (384, 15, 1408, (928, 672, 512, 320)),
}


def audio_vae_configs(size):
    """Return independent encoder/decoder kwargs. The legacy 42M model remains loadable."""
    enc, dec = dict(DEFAULT_ENCODER_CONFIG), dict(DEFAULT_DECODER_CONFIG)
    size = size.lower()
    if size == "42m":
        return enc, dec
    if size not in _AUDIO_SIZES:
        raise ValueError(f"Unknown audio VAE size {size!r}, expected 42m/64m/96m/128m/196m")
    width, depth, hidden, channels = _AUDIO_SIZES[size]
    latent = 768 if size == "196m" else 128
    enc.update(latent_dim=latent, stem_channels=(64, 128, 256), model_dim=width, num_layers=depth,
               num_heads=width // 64, swiglu_hidden=hidden)
    dec.update(latent_dim=latent, model_dim=channels[0], up_channels=channels, num_res_blocks=(3, 2, 1, 2))
    return enc, dec


@dataclass
class CausalAudioVAEOutput(AutoencoderOutput):
    '''Output of :class:`CausalAudioVAE` encode / decode / forward passes.'''


class CausalAudioVAE(AudioAutoencoder):
    '''Causal audio autoencoder aware of the codon ``AudioAutoencoder`` contract.

    Args:
        encoder_config (Mapping, optional): Keyword arguments for :class:`CausalAudioVAEEncoder`.
            Defaults to the exact-budget research encoder preset (24M parameters).
        decoder_config (Mapping, optional): Keyword arguments for :class:`CausalAudioVAEDecoder`.
            Defaults to the exact-budget research decoder preset (18M parameters).
        sample_rate (int, optional): Expected waveform sample rate in Hz; None disables validation. Defaults to 16000.
        preset (str, optional): 42m (legacy), 64m, 96m, 128m or 196m. 196m uses 768 latent channels.
        upsample (str): transpose, nearest, or hybrid (only the first stage uses transposed convolution).
        sphere (bool): Project each latent frame to radius sqrt(latent_dim).
        latent_noise (float): Maximum random rotation in radians during training with sphere enabled.
        output_gain (float): Positive scale applied to the decoded waveform.
        scaling_factor (float, optional): Latent scaling convention metadata. Defaults to 1.0.
        encoder (CausalAudioVAEEncoder, optional): Pre-built encoder instance (mutually exclusive with encoder_config).
        decoder (CausalAudioVAEDecoder, optional): Pre-built decoder instance (mutually exclusive with decoder_config).

    Attributes:
        encoder (CausalAudioVAEEncoder): Waveform encoder.
        decoder (CausalAudioVAEDecoder): Latent decoder.
        latent_dim (int): Number of latent channels.
        latent_channels (int): Alias of ``latent_dim``.
        hop_length (int): Input samples per latent frame.
        sample_rate (int): Expected input sample rate in Hz.
    '''

    def __init__(
        self,
        encoder_config: Optional[Mapping[str, Any]] = None,
        decoder_config: Optional[Mapping[str, Any]] = None,
        sample_rate: Optional[int] = 16000,
        scaling_factor: float = 1.0,
        encoder: Optional[CausalAudioVAEEncoder] = None,
        decoder: Optional[CausalAudioVAEDecoder] = None,
        *,
        preset: Optional[str] = None,
        upsample: str = "transpose",
        sphere: bool = False,
        latent_noise: float = 0.0,
        output_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if preset is not None:
            if any(v is not None for v in (encoder, decoder, encoder_config, decoder_config)):
                raise ValueError("preset cannot be combined with explicit encoder or decoder")
            encoder_config, decoder_config = audio_vae_configs(preset)
        if encoder is not None and encoder_config is not None:
            raise ValueError('pass either encoder or encoder_config, not both')
        if decoder is not None and decoder_config is not None:
            raise ValueError('pass either decoder or decoder_config, not both')
        if encoder is None:
            if encoder_config is None:
                encoder_kwargs = {}
            elif isinstance(encoder_config, Mapping):
                encoder_kwargs = dict(encoder_config)
            else:
                raise TypeError('encoder_config must be a mapping or None')
            encoder = CausalAudioVAEEncoder(**encoder_kwargs)
        if decoder is None:
            if decoder_config is None:
                decoder_kwargs = {}
            elif isinstance(decoder_config, Mapping):
                decoder_kwargs = dict(decoder_config)
            else:
                raise TypeError('decoder_config must be a mapping or None')
            decoder = CausalAudioVAEDecoder(**decoder_kwargs)
        self.encoder = encoder
        self.decoder = decoder
        if self.encoder.latent_dim != self.decoder.latent_dim:
            raise ValueError('encoder/decoder latent_dim mismatch')
        if self.encoder.hop_length != self.decoder.hop_length:
            raise ValueError('encoder/decoder hop_length mismatch')
        self.hop_length = self.encoder.hop_length
        self.reconstruction_delay = self.hop_length
        self.latent_dim = self.encoder.latent_dim
        self.latent_channels = self.latent_dim
        self.sample_rate = sample_rate
        self.scaling_factor = scaling_factor

        self.configure_audio(upsample, sphere, latent_noise, output_gain)

    def configure_audio(self, upsample, sphere, latent_noise, output_gain):
        """Configure once before moving to a device or creating the optimizer."""
        if upsample not in ("transpose", "nearest", "hybrid"):
            raise ValueError("Unknown upsample mode")
        if not 0 <= latent_noise <= 1 or (latent_noise and not sphere):
            raise ValueError("latent_noise requires sphere and must be in [0, 1]")
        if not 0 < output_gain < float("inf"):
            raise ValueError("Invalid output gain")
        if getattr(self, "upsample", "transpose") not in ("transpose", upsample):
            raise ValueError("Build a new decoder to change upsample mode")
        if upsample != "transpose":
            for i, block in enumerate(self.decoder.up_blocks):
                if (i == 0 and upsample == "hybrid") or isinstance(block.up, NearestCausalUpsample):
                    continue
                block.up = NearestCausalUpsample(block).to(next(block.parameters()))
        self.upsample = upsample
        self.sphere = sphere
        self.latent_noise = latent_noise
        self.output_gain = output_gain

    def _project(self, z):
        if not self.sphere:
            return z
        return project_sphere(z, self.latent_noise if self.training else 0.0)

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalAudioVAEState:
        '''Allocates encoder + decoder streaming state for a new sequence.'''
        return CausalAudioVAEState(
            encoder=self.encoder.init_state(batch_size, device=device, dtype=dtype),
            decoder=self.decoder.init_state(batch_size, device=device, dtype=dtype),
        )

    def encode(
        self,
        audio: torch.Tensor,
        state: Optional[CausalAudioEncoderState] = None,
    ) -> CausalAudioVAEOutput:
        '''Encode waveform ``[B, input_channels, T]`` to an output holding ``latent``.'''
        latent = self._project(self.encoder(audio, state=state))
        return CausalAudioVAEOutput(
            latent=latent,
            aux={'length': audio.shape[-1], 'frames': latent.shape[-1]},
        )

    def decode(
        self,
        latent: Union[torch.Tensor, AutoencoderOutput],
        target_length: Optional[int] = None,
        state: Optional[CausalAudioDecoderState] = None,
    ) -> torch.Tensor:
        '''Decode a dense latent tensor (or encoder output) to a waveform.'''
        self._validate_target_length(target_length)
        z = self._extract_latent(latent)
        waveform = self.decoder(z, state=state)
        if target_length is not None:
            waveform = waveform[..., :target_length]
        return waveform if self.output_gain == 1 else waveform * self.output_gain

    def encode_chunk(
        self,
        audio: torch.Tensor,
        state: CausalAudioEncoderState,
    ) -> torch.Tensor:
        '''Streaming encoder step returning the latent frames for this chunk.'''
        return self._project(self.encoder(audio, state=state))

    def decode_chunk(
        self,
        latent: torch.Tensor,
        state: CausalAudioDecoderState,
        target_length: Optional[int] = None,
    ) -> torch.Tensor:
        '''Streaming decoder step returning the waveform frames for this chunk.'''
        return self.decode(latent, target_length=target_length, state=state)

    @staticmethod
    def _validate_target_length(target_length: Optional[int]) -> None:
        if target_length is not None and (
            not isinstance(target_length, int)
            or isinstance(target_length, bool)
            or target_length < 0
        ):
            raise ValueError(
                f'target_length must be a non-negative int or None, got {target_length!r}'
            )

    def forward_chunk(
        self,
        audio: torch.Tensor,
        state: CausalAudioVAEState,
        target_length: Optional[int] = None,
    ) -> torch.Tensor:
        '''Run encoder + decoder on one waveform chunk with a shared streaming state.'''
        if not isinstance(state, CausalAudioVAEState):
            raise TypeError(
                f'state must be CausalAudioVAEState, got {type(state).__name__}'
            )
        latent = self.encode_chunk(audio, state.encoder)
        return self.decode_chunk(latent, state.decoder, target_length=target_length)

    def forward(
        self,
        x: torch.Tensor,
        sample_rate: Optional[int] = None,
    ) -> CausalAudioVAEOutput:
        '''Encode + decode a waveform, cropping the reconstruction to its original length.'''
        original_length = x.shape[-1]
        padded = self.preprocess(x, sample_rate)
        output = self.encode(padded)
        output.reconstruction = self.decode(output.latent)[..., :original_length]
        output.aux['length'] = original_length
        return output

    def parameter_counts(self) -> Dict[str, int]:
        '''Returns encoder / decoder / total learnable parameter counts.'''
        return {
            'encoder': count_parameters(self.encoder),
            'decoder': count_parameters(self.decoder),
            'total': count_parameters(self),
        }


def count_parameters(module: nn.Module) -> int:
    '''Counts learnable parameters of a module.'''
    return sum(p.numel() for p in module.parameters())
