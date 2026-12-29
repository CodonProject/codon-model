from typing import Literal, Tuple, Union
import torch
import torch.nn as nn
from codon.base import BasicModel
from codon.block.activation import get_activation


class ConvBlock(BasicModel):
    '''
    General Convolution Block (Conv-Norm-Act-Dropout).

    Supports 1D, 2D, and 3D convolutions, as well as various normalization and activation function configurations.

    Attributes:
        conv (nn.Module): The convolution layer (Conv1d, Conv2d, or Conv3d).
        norm (nn.Module, optional): The normalization layer.
        act (nn.Module, optional): The activation function.
        dropout (nn.Dropout, optional): The dropout layer.
        pre_norm (bool): Whether to use Pre-Norm structure.
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, ...]] = 3,
        stride: Union[int, Tuple[int, ...]] = 1,
        padding: Union[int, Tuple[int, ...], str] = 0,
        dilation: Union[int, Tuple[int, ...]] = 1,
        groups: int = 1,
        bias: bool = True,
        dim: int = 2,
        norm: str = 'batch',
        activation: str = 'relu',
        dropout: float = 0.0,
        pre_norm: bool = False,
        leaky_relu: float = 0.1,
        padding_mode: Literal['zeros', 'reflect', 'replicate', 'circular'] = 'zeros',
        act_before_norm: bool = False,
    ):
        '''
        Initializes the ConvBlock.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size (Union[int, Tuple[int, ...]], optional): Kernel size. Defaults to 3.
            stride (Union[int, Tuple[int, ...]], optional): Stride. Defaults to 1.
            padding (Union[int, Tuple[int, ...], str], optional): Padding. Defaults to 0.
            dilation (Union[int, Tuple[int, ...]], optional): Dilation factor. Defaults to 1.
            groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
            bias (bool, optional): Whether to use bias. Defaults to True.
            dim (int, optional): Convolution dimension (1, 2, 3). Defaults to 2.
            norm (str, optional): Normalization type ('batch', 'group', 'layer', 'instance', None). Defaults to 'batch'.
            activation (str, optional): Activation function type ('relu', 'leaky_relu', 'gelu', 'silu', 'tanh', 'sigmoid', None). Defaults to 'relu'.
            dropout (float, optional): Dropout probability. Defaults to 0.0.
            pre_norm (bool, optional): Whether to use Pre-Norm (Norm-Conv-Act) structure. Defaults to False (Conv-Norm-Act).
            leaky_relu (float, optional): Negative slope for LeakyReLU. Defaults to 0.1.
            padding_mode (str, optional): Padding mode for the convolution. Defaults to 'zeros'.
            act_before_norm (bool, optional): When pre_norm is False, run activation before normalization
                (Conv-Act-Norm-Dropout). Used by TDNN-style blocks such as SERes2Block. Defaults to False.
        '''
        super().__init__()
        
        self.pre_norm = pre_norm
        self.padding_mode = padding_mode
        self.act_before_norm = bool(act_before_norm)
        
        if dim == 1:
            conv_class = nn.Conv1d
        elif dim == 2:
            conv_class = nn.Conv2d
        elif dim == 3:
            conv_class = nn.Conv3d
        else:
            raise ValueError(f'Unsupported dimension: {dim}')
            
        self.conv = conv_class(
            in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=bias, padding_mode=padding_mode
        )
        
        self.norm = None
        if norm is not None:
            norm_channels = in_channels if pre_norm else out_channels
            if norm == 'batch':
                if dim == 1: self.norm = nn.BatchNorm1d(norm_channels)
                elif dim == 2: self.norm = nn.BatchNorm2d(norm_channels)
                elif dim == 3: self.norm = nn.BatchNorm3d(norm_channels)
            elif norm == 'group':
                num_groups = 32 if norm_channels % 32 == 0 else min(norm_channels, 8)
                self.norm = nn.GroupNorm(num_groups, norm_channels)
            elif norm == 'layer':
                self.norm = nn.GroupNorm(1, norm_channels) 
            elif norm == 'instance':
                if dim == 1: self.norm = nn.InstanceNorm1d(norm_channels)
                elif dim == 2: self.norm = nn.InstanceNorm2d(norm_channels)
                elif dim == 3: self.norm = nn.InstanceNorm3d(norm_channels)
            else:
                raise ValueError(f'Unsupported normalization: {norm}')

        self.act = None if activation is None else get_activation(activation)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        '''
        if self.pre_norm:
            if self.norm: x = self.norm(x)
            if self.act: x = self.act(x)
            x = self.conv(x)
            if self.dropout: x = self.dropout(x)
        else:
            x = self.conv(x)
            if self.act_before_norm:
                if self.act: x = self.act(x)
                if self.norm: x = self.norm(x)
            else:
                if self.norm: x = self.norm(x)
                if self.act: x = self.act(x)
            if self.dropout: x = self.dropout(x)
            
        return x
