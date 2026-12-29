from typing import Optional
import torch
import torch.nn as nn
from codon.base import BasicModel

from .block import ConvBlock
from .se import SEBlock


def _same_padding(kernel_size, dilation, dim):
    '''Symmetric "same" padding for an odd kernel in 1/2/3 dimensions.'''
    if isinstance(kernel_size, (tuple, list)):
        return tuple(dilation * (int(k) - 1) // 2 for k in kernel_size)
    padding = dilation * (int(kernel_size) - 1) // 2
    return padding if dim == 1 else (padding,) * dim


class SERes2Block(BasicModel):
    '''Squeeze-and-Excitation Res2Net block, configurable for 1D/2D/3D inputs.

    The channels are split into ``scale`` groups. Each group is processed by a
    residual hierarchy of convolution blocks (Res2Net), concatenated, fused by a
    pointwise convolution and recalibrated by a Squeeze-and-Excitation block.
    A pointwise shortcut is used when ``in_channels != out_channels``.

    Args:
        in_channels: Input channels.
        out_channels: Output channels. Defaults to ``in_channels``.
        kernel_size: Kernel size of the Res2Net branch convolutions.
        dilation: Dilation of the Res2Net branch convolutions.
        scale: Number of channel groups.
        se_reduction: Reduction ratio of the SE block.
        dim: Input dimensionality (1, 2 or 3).
        norm: Normalization type passed to :class:`ConvBlock`.
        activation: Activation passed to :class:`ConvBlock`.
        dropout: Dropout used inside the TDNN convolution blocks.
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        kernel_size: int = 3,
        dilation: int = 1,
        scale: int = 8,
        se_reduction: int = 16,
        dim: int = 1,
        norm: str = 'batch',
        activation: str = 'relu',
        dropout: float = 0.0,
    ):
        super().__init__()
        out_channels = int(in_channels if out_channels is None else out_channels)
        in_channels = int(in_channels)
        kernel_size = int(kernel_size)
        dilation = int(dilation)
        scale = int(scale)
        dim = int(dim)
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError('channels must be positive')
        if kernel_size <= 0 or dilation <= 0:
            raise ValueError('kernel_size and dilation must be positive')
        if scale < 1:
            raise ValueError(f'scale must be >= 1, got {scale}')
        if out_channels % scale != 0:
            raise ValueError(f'out_channels ({out_channels}) must be divisible by scale ({scale})')
        if dim not in (1, 2, 3):
            raise ValueError(f'dim must be 1, 2 or 3, got {dim}')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.scale = scale
        self.dim = dim
        self.se_reduction = int(se_reduction)

        def conv_block(cin, cout, k, d, pad):
            return ConvBlock(
                cin, cout, kernel_size=k, dilation=d, padding=pad, bias=True,
                dim=dim, norm=norm, activation=activation, dropout=dropout,
                act_before_norm=True,
            )

        self.tdnn1 = conv_block(in_channels, out_channels, 1, 1, 0)
        width = out_channels // scale
        branch_padding = _same_padding(kernel_size, dilation, dim)
        self.branches = nn.ModuleList(
            [conv_block(width, width, kernel_size, dilation, branch_padding) for _ in range(scale - 1)]
        )
        self.tdnn2 = conv_block(out_channels, out_channels, 1, 1, 0)
        # SpeechBrain's ECAPA SE layers use bias in both bottleneck convolutions.
        self.se = SEBlock(out_channels, reduction=self.se_reduction, dim=dim, bias=True)
        if in_channels != out_channels:
            self.shortcut = ConvBlock(
                in_channels, out_channels, kernel_size=1, padding=0, bias=True,
                dim=dim, norm=None, activation=None, dropout=0.0,
            )
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.ndim != self.dim + 2:
            raise ValueError(f'SERes2Block(dim={self.dim}) expects {self.dim + 2}D input, got {x.ndim}D')
        if x.shape[1] != self.in_channels:
            raise ValueError(f'SERes2Block expects {self.in_channels} channels, got {x.shape[1]}')

        identity = self.shortcut(x) if self.shortcut is not None else x

        x = self.tdnn1(x)
        chunks = torch.chunk(x, self.scale, dim=1)
        outputs = [chunks[0]]
        previous = chunks[0]
        for index in range(1, self.scale):
            branch_input = chunks[index] if index == 1 else chunks[index] + previous
            previous = self.branches[index - 1](branch_input)
            outputs.append(previous)
        x = torch.cat(outputs, dim=1) if self.scale > 1 else outputs[0]
        x = self.tdnn2(x)
        x = self.se(x, lengths=lengths)
        return identity + x


SERes2NetBlock = SERes2Block
