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

from codon import *

from typing import Any, Mapping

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
    ) -> None:
        super().__init__()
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
        self.latent_dim = self.encoder.latent_dim
        self.latent_channels = self.latent_dim
        self.sample_rate = sample_rate
        self.scaling_factor = scaling_factor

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
        latent = self.encoder(audio, state=state)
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
        return waveform

    def encode_chunk(
        self,
        audio: torch.Tensor,
        state: CausalAudioEncoderState,
    ) -> torch.Tensor:
        '''Streaming encoder step returning the latent frames for this chunk.'''
        return self.encoder(audio, state=state)

    def decode_chunk(
        self,
        latent: torch.Tensor,
        state: CausalAudioDecoderState,
        target_length: Optional[int] = None,
    ) -> torch.Tensor:
        '''Streaming decoder step returning the waveform frames for this chunk.'''
        self._validate_target_length(target_length)
        z = self._extract_latent(latent)
        waveform = self.decoder(z, state=state)
        if target_length is not None:
            waveform = waveform[..., :target_length]
        return waveform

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
