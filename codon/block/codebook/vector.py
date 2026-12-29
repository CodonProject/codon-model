import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel
from codon.block.conv import ConvBlock


def _wn_conv_block(in_channels: int, out_channels: int, kernel_size: int = 1) -> ConvBlock:
    '''Bare weight-normalized Conv1d wrapped in a ConvBlock (no activation, norm or dropout).'''
    block = ConvBlock(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        dim=1,
        norm=None,
        activation=None,
        dropout=0.0,
        pre_norm=False,
    )
    nn.init.trunc_normal_(block.conv.weight, std=0.02)
    if block.conv.bias is not None:
        nn.init.constant_(block.conv.bias, 0.0)
    block.conv = nn.utils.parametrizations.weight_norm(block.conv)
    return block


class VectorQuantize(BasicModel):
    '''
    Vector quantizer with factorized, L2-normalized codes (ViT-VQGAN style).

    Attributes:
        codebook_size (int): Number of codebook entries.
        codebook_dim (int): Dimension of each codebook entry.
        in_proj (ConvBlock): 1x1 WNConv that projects the input to the codebook space.
        out_proj (ConvBlock): 1x1 WNConv that projects back to the input space.
        codebook (nn.Embedding): The codebook embeddings.
    '''

    def __init__(self, input_dim: int, codebook_size: int, codebook_dim: int):
        '''
        Args:
            input_dim (int): Channels of the quantizer input/output.
            codebook_size (int): Number of codebook entries.
            codebook_dim (int): Dimension of each codebook entry.
        '''
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim

        self.in_proj = _wn_conv_block(input_dim, codebook_dim, kernel_size=1)
        self.out_proj = _wn_conv_block(codebook_dim, input_dim, kernel_size=1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def forward(self, z: torch.Tensor):
        '''
        Quantizes z and returns the projected quantized tensor plus losses.

        Args:
            z (torch.Tensor): Input of shape [B, D, T].

        Returns:
            Tuple: ``z_q`` [B, D, T], ``commitment_loss`` [B], ``codebook_loss`` [B],
                codebook indices [B, T] and projected latents ``z_e`` [B, codebook_dim, T].
        '''
        z_e = self.in_proj(z)
        z_q, indices = self.decode_latents(z_e)

        commitment_loss = F.mse_loss(z_e, z_q.detach(), reduction='none').mean([1, 2])
        codebook_loss = F.mse_loss(z_q, z_e.detach(), reduction='none').mean([1, 2])

        # Straight-through estimator: identity in the forward pass, gradient to z_e in the backward pass.
        z_q = z_e + (z_q - z_e).detach()
        z_q = self.out_proj(z_q)

        return z_q, commitment_loss, codebook_loss, indices, z_e

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        '''Looks up codebook vectors for ``embed_id`` of shape [B, T].'''
        return F.embedding(embed_id, self.codebook.weight)

    def decode_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        '''Looks up codebook vectors for ``embed_id`` of shape [B, T], returning [B, codebook_dim, T].'''
        return self.embed_code(embed_id).transpose(1, 2)

    def decode_latents(self, latents: torch.Tensor):
        '''
        Finds the nearest codebook entry for each frame of ``latents``.

        Args:
            latents (torch.Tensor): [B, codebook_dim, T] tensor in the codebook space.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Quantized vectors [B, codebook_dim, T]
                and codebook indices [B, T].
        '''
        encodings = latents.transpose(1, 2).reshape(-1, latents.shape[1])
        codebook = self.codebook.weight

        encodings = F.normalize(encodings)
        codebook = F.normalize(codebook)

        dist = (
            encodings.pow(2).sum(1, keepdim=True)
            - 2 * encodings @ codebook.t()
            + codebook.pow(2).sum(1, keepdim=True).t()
        )
        indices = (-dist).max(1)[1].reshape(latents.shape[0], -1)
        z_q = self.decode_code(indices)
        return z_q, indices
