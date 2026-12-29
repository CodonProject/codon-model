from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from codon.base import BasicModel
from codon.model.types.autoencoder import AutoencoderOutput
from codon.model.types.image import ImageAutoencoder
import json


@dataclass
class AutoVisionEncoderOutput(AutoencoderOutput):
    '''
    Output of autoencoder vision model encoder.

    Inherits ``AutoencoderOutput`` (``reconstruction``, ``latent``, ``codes``,
    ``hidden_states``, ``losses``, ``aux``) and keeps the legacy Motif field
    names as synced aliases:

        latent <-> z_q, codes <-> indices,
        losses['quant'] <-> loss, aux['grid_shape'] <-> grid_shape

    Attributes:
        z_q (torch.Tensor, optional): Quantized latent tensor (alias of ``latent``).
        loss (torch.Tensor, optional): Quantization loss (aliased at ``losses['quant']``).
        indices (torch.Tensor, optional): Quantized indices (alias of ``codes``).
        grid_shape (tuple, optional): Grid shape as (num_patches_h, num_patches_w)
            (aliased at ``aux['grid_shape']``).
        entropy (torch.Tensor, optional): Average bit-wise entropy from codebook.
        perplexity (torch.Tensor, optional): Perplexity calculated as 2^entropy.
    '''
    z_q: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    indices: Optional[torch.Tensor] = None
    grid_shape: Optional[tuple] = None
    entropy: Optional[torch.Tensor] = None
    perplexity: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if self.latent is None:
            self.latent = self.z_q
        if self.z_q is None:
            self.z_q = self.latent
        if self.codes is None:
            self.codes = self.indices
        if self.indices is None:
            self.indices = self.codes
        if self.loss is not None:
            self.losses.setdefault('quant', self.loss)
        elif 'quant' in self.losses:
            self.loss = self.losses['quant']
        if self.grid_shape is not None:
            self.aux.setdefault('grid_shape', self.grid_shape)
        elif 'grid_shape' in self.aux:
            self.grid_shape = self.aux['grid_shape']


@dataclass
class AutoVisionDecoderOutput(AutoencoderOutput):
    '''
    Output of autoencoder vision model decoder.

    Inherits ``AutoencoderOutput`` (``reconstruction``, ``latent``, ``codes``,
    ``hidden_states``, ``losses``, ``aux``) and keeps the legacy Motif field
    names as synced aliases:

        reconstruction <-> reconstructed, aux['grid_shape'] <-> grid_shape

    Attributes:
        reconstructed (torch.Tensor, optional): Reconstructed output tensor (alias
            of ``reconstruction``).
        grid_shape (tuple, optional): Grid shape as (num_patches_h, num_patches_w)
            (aliased at ``aux['grid_shape']``).
    '''
    reconstructed: Optional[torch.Tensor] = None
    grid_shape: Optional[tuple] = None

    def __post_init__(self) -> None:
        if self.reconstruction is None:
            self.reconstruction = self.reconstructed
        if self.reconstructed is None:
            self.reconstructed = self.reconstruction
        if self.grid_shape is not None:
            self.aux.setdefault('grid_shape', self.grid_shape)
        elif 'grid_shape' in self.aux:
            self.grid_shape = self.aux['grid_shape']


class KVCache:
    '''
    Key-Value Cache container to manage dynamic state during autoregressive generation.
    '''
    def __init__(self) -> None:
        # states list: each element is a tuple of (past_key, past_value) for a layer
        self.states: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def update(self, next_states: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        '''Update the cache states with the newly computed KV projections.'''
        self.states = next_states

    @property
    def current_len(self) -> int:
        '''Return the current sequence length of stored keys.'''
        if not self.states or self.states[0] is None:
            return 0
        # Shape of key is expected to be [batch, heads, seq_len, head_dim]
        return self.states[0][0].shape[-2]

    def clear(self) -> None:
        '''Flush the cache.'''
        self.states = []



class AutoencoderVisionModel(ImageAutoencoder):
    '''
    Base class for Motif autoencoder vision models with encoding/decoding capabilities.

    Inherits ``ImageAutoencoder`` (and therefore ``Autoencoder``). Subclasses
    implement the ``_encode`` / ``_decode`` hook protocol; ``encode`` returns an
    ``AutoVisionEncoderOutput`` and ``decode`` returns an ``AutoVisionDecoderOutput``
    (both inherit ``AutoencoderOutput``). A full-image ``forward`` is optional:
    the inherited ``Autoencoder.forward`` raises ``NotImplementedError`` unless
    the subclass overrides it.

    Attributes:
        gradient_checkpointing (bool): Whether gradient checkpointing is enabled.
        codebook_size (int): Codebook size (0 when the model is not quantized).
    '''
    def __init__(self):
        super().__init__()
        self.codebook_size: int = 0

    @staticmethod
    def compute_psnr(img1: torch.Tensor, img2: torch.Tensor, max_value: float = 1.0) -> torch.Tensor:
        '''
        Compute Peak Signal-to-Noise Ratio between two images.

        Args:
            img1 (torch.Tensor): Reference image tensor.
            img2 (torch.Tensor): Comparison image tensor.
            max_value (float): Maximum possible pixel value. Defaults to 1.0.

        Returns:
            torch.Tensor: PSNR value in dB (higher is better).
        '''
        mse = torch.mean((img1 - img2) ** 2)
        psnr = 10 * torch.log10(max_value ** 2 / mse)
        return psnr

    def encode(self, x: torch.Tensor, **kwargs) -> AutoVisionEncoderOutput:
        '''
        Encode an image to latent representation.

        Args:
            x (torch.Tensor): Input image tensor with shape [batch, channels, height, width].
            **kwargs: Forwarded to ``_encode``.

        Returns:
            AutoVisionEncoderOutput: Output containing latent representation and grid_shape.
        '''
        return self._encode(x, **kwargs)

    def decode(
        self,
        encoder_output: AutoVisionEncoderOutput,
        **kwargs,
    ) -> AutoVisionDecoderOutput:
        '''
        Decode a latent representation to an image.

        Args:
            encoder_output (AutoVisionEncoderOutput): Output from encode method containing
                                                      latent representation and grid_shape.
            **kwargs: Forwarded to ``_decode``.

        Returns:
            AutoVisionDecoderOutput: Output containing reconstructed image and grid_shape.
        '''
        return self._decode(encoder_output, **kwargs)

    def encode_latent(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        '''
        Encode an image to a dense latent tensor laid out in convolutions-first order.

        Args:
            x (torch.Tensor): Input image tensor with shape [batch, channels, height, width].
            **kwargs: Forwarded to ``encode``.

        Returns:
            torch.Tensor: Dense latent tensor with shape [batch, latent_channels, grid_h, grid_w].
                ``decode_latent`` accepts this layout directly.
        '''
        output = self.encode(x, **kwargs)
        latent = output.latent
        if latent is None:
            raise ValueError(f'{type(self).__name__}.encode returned an output without a latent tensor')
        grid_shape = output.grid_shape
        if grid_shape is None:
            grid_shape = output.aux.get('grid_shape')
        if grid_shape is None:
            raise ValueError(f'{type(self).__name__}.encode returned an output without grid_shape')
        grid_h, grid_w = int(grid_shape[0]), int(grid_shape[1])
        patches_per_batch = grid_h * grid_w
        if latent.shape[0] % patches_per_batch != 0:
            raise ValueError(
                f'latent batch size {latent.shape[0]} is not divisible by patches per image {patches_per_batch}'
            )
        batch_size = latent.shape[0] // patches_per_batch
        latent_channels = int(getattr(self, 'latent_channels', latent.shape[-1]))
        if latent.shape[-1] != latent_channels:
            raise ValueError(
                f'latent last dimension {latent.shape[-1]} does not match latent_channels {latent_channels}'
            )
        return (
            latent.reshape(batch_size, grid_h, grid_w, latent_channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

    def decode_latent(self, latent: torch.Tensor, **kwargs) -> torch.Tensor:
        '''
        Decode a dense latent tensor into an image using the patch decoder and stitching.

        Args:
            latent (torch.Tensor): Dense latent tensor with shape [batch, latent_channels, grid_h, grid_w].
            **kwargs: Forwarded to ``decode``.

        Returns:
            torch.Tensor: Reconstructed image (patches stitched back to a full image when
                the model provides ``_reconstruct_image``).
        '''
        if latent.ndim != 4:
            raise ValueError(f'Expected a 4D latent tensor [B, C, H, W], got shape {tuple(latent.shape)}')
        batch_size, latent_channels, grid_h, grid_w = latent.shape
        grid_shape = (grid_h, grid_w)
        flat = latent.permute(0, 2, 3, 1).reshape(-1, latent_channels)
        encoder_output = AutoVisionEncoderOutput(
            z_q=flat,
            latent=flat,
            grid_shape=grid_shape,
        )
        decoder_output = self.decode(encoder_output, **kwargs)
        patches = decoder_output.reconstructed
        if patches is None:
            patches = decoder_output.reconstruction
        if patches is None:
            raise ValueError(f'{type(self).__name__}.decode returned an output without reconstructed patches')
        reconstruct = getattr(self, '_reconstruct_image', None)
        if callable(reconstruct):
            return reconstruct(patches, grid_shape)
        return patches

    def _encode(self, x: torch.Tensor, **kwargs) -> AutoVisionEncoderOutput:
        raise NotImplementedError('Subclasses must implement _encode method')

    def _decode(self, encoder_output: AutoVisionEncoderOutput, **kwargs) -> AutoVisionDecoderOutput:
        raise NotImplementedError('Subclasses must implement _decode method')


class VisionEmbedding(BasicModel):
    def __init__(
        self, 
        hidden_dim: int, 
        dead_codes: Union[List[int], str],
        codebook_dim: int = 15,
        vision_model: Optional[AutoencoderVisionModel] = None
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.codebook_dim = codebook_dim
        self.original_vocab_size = 2 ** codebook_dim
        
        self.vision_model = vision_model
        
        if isinstance(dead_codes, str):
            with open(dead_codes, 'r', encoding='utf-8') as f:
                data: dict = json.load(f)
                dead_codes_list = data.get('dead_codes', [])
        else:
            dead_codes_list = dead_codes
            
        dead_codes_set = set(dead_codes_list)
        
        self.effective_vocab_size = self.original_vocab_size - len(dead_codes_set) + 1
        self.embedding = nn.Embedding(self.effective_vocab_size, hidden_dim)
        
        mapping = torch.full((self.original_vocab_size,), self.effective_vocab_size - 1, dtype=torch.long)
        
        active_codes = [i for i in range(self.original_vocab_size) if i not in dead_codes_set]
        for new_idx, old_idx in enumerate(active_codes):
            mapping[old_idx] = new_idx
            
        self.register_buffer('index_mapping', mapping)
    
    def forward(self, original_indices: torch.Tensor) -> torch.Tensor:
        mapped_indices = self.index_mapping[original_indices]
        return self.embedding(mapped_indices)
    
    @torch.no_grad()
    @torch.compiler.disable
    def embed_image(self, image: torch.Tensor) -> torch.Tensor:
        if self.vision_model is None:
            raise ValueError
        
        self.vision_model.eval()
        
        enc_out = self.vision_model.encode(image)
        
        batch_size = image.size(0)
        indices = enc_out.indices.view(batch_size, -1)
        
        return self.forward(indices)
