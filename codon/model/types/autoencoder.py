from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union
import torch
from codon.base import BasicModel
from typing import ClassVar

import inspect


@dataclass
class AutoencoderOutput:
    '''
    Output of an autoencoder encode / decode / forward pass.

    Attributes:
        reconstruction (torch.Tensor, optional): Reconstructed input, filled by
            ``forward``. None on ``encode``.
        latent (torch.Tensor, optional): Latent tensor produced by the encoder
            (the quantized latent for VQ models, the sampled latent for VAEs).
        codes (torch.Tensor, optional): Discrete codebook indices for quantized
            autoencoders.
        hidden_states (torch.Tensor, optional): Continuous representation before
            quantization, or the last encoder hidden state.
        losses (Dict[str, torch.Tensor]): Model-internal regularization losses,
            e.g. ``'vq/commitment_loss'``, ``'vq/codebook_loss'``, ``'quant'``.
        aux (Dict[str, Any]): Extra metadata such as ``grid_shape``, the original
            spatial size, or the audio ``length``.
    '''
    reconstruction: Optional[torch.Tensor] = None
    latent: Optional[torch.Tensor] = None
    codes: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
    losses: Dict[str, torch.Tensor] = field(default_factory=dict)
    aux: Dict[str, Any] = field(default_factory=dict)


class Autoencoder(BasicModel):
    '''
    Base class for audio / image autoencoders.

    ## Interface

    Subclasses provide an encode-decode pass:

        encode(x, **kwargs) -> AutoencoderOutput
        decode(latent_or_output, **kwargs) -> torch.Tensor | AutoencoderOutput
        forward(x, **kwargs) -> AutoencoderOutput   # reconstruction filled

    The base implementations raise ``NotImplementedError``; intermediate layers
    (and some subclasses that only implement ``_encode`` / ``_decode``) may not
    define them. A subclass that defines ``forward`` **must accept ``x`` as a
    parameter (or accept ``**kwargs``)**; this is validated when the subclass is
    created, so a bad signature fails at import instead of at call time.

    ## Reserved metadata

    Class attributes reserved for downstream consumers (latent diffusion pairing,
    tooling, etc.). They default to None / 1.0 and can be set as class attributes
    or instance attributes by subclasses:

        modality          'audio' / 'image' (set by the modality subclass)
        latent_dim        number of latent channels
        latent_channels   alias of latent_dim for [B, C, ...] latents
        scaling_factor    convention: z_diffusion = encode(x).latent * scaling_factor
    '''

    modality: ClassVar[Optional[str]] = None
    latent_dim: Optional[int] = None
    latent_channels: Optional[int] = None
    scaling_factor: float = 1.0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._validate_modality()
        cls._validate_forward_contract()

    @classmethod
    def _validate_modality(cls) -> None:
        modality = getattr(cls, 'modality', None)
        if modality not in (None, 'audio', 'image'):
            raise TypeError(
                f'{cls.__name__}.modality must be None, \'audio\' or \'image\', '
                f'got {modality!r}'
            )

    @classmethod
    def _validate_forward_contract(cls) -> None:
        forward = cls.__dict__.get('forward')
        if forward is None:
            return  # intermediate layers may leave forward unimplemented
        try:
            params = inspect.signature(forward).parameters
        except (TypeError, ValueError):
            return  # C extension / uninspectable callable, skip static validation
        names = set(params)
        has_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
        if 'x' not in names and not has_kwargs:
            raise TypeError(
                f'{cls.__name__}.forward must accept `x` as a parameter '
                f'(Autoencoder contract) or accept **kwargs. '
                f'Got signature: {inspect.signature(forward)}'
            )

    def encode(self, x: torch.Tensor, **kwargs) -> AutoencoderOutput:
        '''Encode an input tensor into an ``AutoencoderOutput``.'''
        raise NotImplementedError(f'{type(self).__name__} must implement encode()')

    def decode(
        self,
        latent: Union[torch.Tensor, AutoencoderOutput],
        **kwargs,
    ) -> Union[torch.Tensor, AutoencoderOutput]:
        '''Decode a latent tensor or an encoder output.'''
        raise NotImplementedError(f'{type(self).__name__} must implement decode()')

    def forward(self, x: torch.Tensor, **kwargs) -> AutoencoderOutput:
        '''Run the full encode-decode pass; the output carries ``reconstruction``.'''
        raise NotImplementedError(f'{type(self).__name__} must implement forward()')

    @staticmethod
    def _extract_latent(latent_or_output: Union[torch.Tensor, AutoencoderOutput]) -> torch.Tensor:
        '''Return the latent tensor from a raw tensor or an ``AutoencoderOutput``.'''
        if isinstance(latent_or_output, AutoencoderOutput):
            if latent_or_output.latent is None:
                raise ValueError(
                    f'{type(latent_or_output).__name__}.latent is None; '
                    'pass the encoder output or the latent tensor directly'
                )
            return latent_or_output.latent
        return latent_or_output
