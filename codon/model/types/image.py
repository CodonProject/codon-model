from typing import Optional
import torch
import torch.nn.functional as F
from typing import ClassVar, Tuple

from .autoencoder import Autoencoder


class ImageAutoencoder(Autoencoder):
    '''
    Base class for image autoencoders.

    Input / output tensors are images of shape ``[B, C, H, W]``; latents are
    ``[B, latent_dim, H // r, W // r]`` where ``r`` is ``downsample_factor``.
    Patch-based models may store their token grid in ``aux['grid_shape']``.

    Reserved metadata (class or instance attributes):
        in_channels       number of input image channels
        out_channels      number of output image channels
        downsample_factor spatial downsampling factor (patch size for patch models)
        latent_dim / latent_channels / scaling_factor: see ``Autoencoder``

    Optional alignment helpers:
        pad_to_multiple(x, multiple=None) -> (padded, original_shape)
        crop_to_shape(x, shape) -> cropped tensor
    '''

    modality: ClassVar[str] = 'image'
    in_channels: Optional[int] = None
    out_channels: Optional[int] = None
    downsample_factor: Optional[int] = None

    def pad_to_multiple(
        self,
        x: torch.Tensor,
        multiple: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        '''
        Right/bottom zero-pads a [B, C, H, W] image to multiples of ``multiple``.

        Args:
            x (torch.Tensor): Image tensor with shape [B, C, H, W].
            multiple (int, optional): Required alignment; defaults to
                ``self.downsample_factor``. None or <= 1 disables padding.

        Returns:
            Tuple[torch.Tensor, Tuple[int, int]]: The padded tensor (or ``x`` itself
                when no padding is needed) and the original ``(height, width)``.
        '''
        if multiple is None:
            multiple = self.downsample_factor
        height, width = int(x.shape[-2]), int(x.shape[-1])
        if multiple is None or multiple <= 1:
            return x, (height, width)
        pad_h = (-height) % multiple
        pad_w = (-width) % multiple
        if pad_h == 0 and pad_w == 0:
            return x, (height, width)
        return F.pad(x, (0, pad_w, 0, pad_h)), (height, width)

    @staticmethod
    def crop_to_shape(x: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        '''
        Crops the last two spatial dimensions of a tensor to ``(height, width)``.

        Args:
            x (torch.Tensor): Tensor with shape [..., H, W].
            shape (Tuple[int, int]): Target ``(height, width)``.

        Returns:
            torch.Tensor: Cropped tensor.
        '''
        height, width = shape
        return x[..., :height, :width]
