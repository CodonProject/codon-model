from typing import Tuple, Union
import torch
from codon.base import BasicModel
from codon.block.activation import get_activation
from .block import ConvBlock


class ResBasicBlock(BasicModel):
    '''
    Residual Basic Block.

    Consists of two convolution layers, supporting standard ResNet and Pre-activation ResNet variants.

    Attributes:
        conv1 (ConvBlock): The first convolution block.
        conv2 (ConvBlock): The second convolution block.
        downsample (ConvBlock, optional): The downsampling block.
        act (nn.Module, optional): The activation function (used in 'original' variant).
        variant (str): The variant type ('original' or 'pre_act').
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, ...]] = 3,
        stride: Union[int, Tuple[int, ...]] = 1,
        padding: Union[int, Tuple[int, ...], str] = 1,
        dilation: Union[int, Tuple[int, ...]] = 1,
        groups: int = 1,
        bias: bool = False,
        dim: int = 2,
        norm: str = 'batch',
        activation: str = 'relu',
        dropout: float = 0.0,
        variant: str = 'original',
    ):
        '''
        Initializes ResBasicBlock.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size (Union[int, Tuple[int, ...]], optional): Kernel size. Defaults to 3.
            stride (Union[int, Tuple[int, ...]], optional): Stride. Defaults to 1.
            padding (Union[int, Tuple[int, ...], str], optional): Padding. Defaults to 1.
            dilation (Union[int, Tuple[int, ...]], optional): Dilation factor. Defaults to 1.
            groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
            bias (bool, optional): Whether to use bias. Defaults to False.
            dim (int, optional): Convolution dimension (1, 2, 3). Defaults to 2.
            norm (str, optional): Normalization type. Defaults to 'batch'.
            activation (str, optional): Activation function type. Defaults to 'relu'.
            dropout (float, optional): Dropout probability. Defaults to 0.0.
            variant (str, optional): Variant type ('original', 'pre_act'). Defaults to 'original'.
        '''
        super().__init__()
        
        self.variant = variant
        self.activation = activation
        
        self.act = get_activation(activation)

        if variant == 'original':
            # Conv1: Conv-Norm-Act
            self.conv1 = ConvBlock(
                in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, dim, norm, activation, dropout, pre_norm=False
            )
            # Conv2: Conv-Norm
            self.conv2 = ConvBlock(
                out_channels, out_channels, kernel_size, 1, padding, dilation, groups, bias, dim, norm, activation=None, dropout=dropout, pre_norm=False
            )
        elif variant == 'pre_act':
            # Conv1: Norm-Act-Conv
            self.conv1 = ConvBlock(
                in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, dim, norm, activation, dropout, pre_norm=True
            )
            # Conv2: Norm-Act-Conv
            self.conv2 = ConvBlock(
                out_channels, out_channels, kernel_size, 1, padding, dilation, groups, bias, dim, norm, activation, dropout, pre_norm=True
            )
        else:
            raise ValueError(f'Unsupported variant: {variant}')

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            if variant == 'original':
                self.downsample = ConvBlock(
                    in_channels, out_channels, kernel_size=1, stride=stride, padding=0, dim=dim, norm=norm, activation=None, bias=bias, pre_norm=False
                )
            elif variant == 'pre_act':
                self.downsample = ConvBlock(
                    in_channels, out_channels, kernel_size=1, stride=stride, padding=0, dim=dim, norm=None, activation=None, bias=bias, pre_norm=False
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        '''
        identity = x

        out = self.conv1(x)
        out = self.conv2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if self.variant == 'original' and self.act is not None:
            out = self.act(out)

        return out
