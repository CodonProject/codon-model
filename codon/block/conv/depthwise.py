from typing import Tuple, Union
import torch
from codon.base import BasicModel
from .block import ConvBlock


class DepthwiseSeparableConv(BasicModel):
    '''
    Depthwise Separable Convolution Block.
    
    Consists of a Depthwise Conv (channel-wise convolution) and a Pointwise Conv (1x1 convolution).
    Significantly reduces the number of parameters and computational cost while maintaining feature extraction capability.

    Attributes:
        depthwise (ConvBlock): The depthwise convolution block.
        pointwise (ConvBlock): The pointwise convolution block.
        use_res (bool): Whether to use residual connection.
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, ...]] = 3,
        stride: Union[int, Tuple[int, ...]] = 1,
        padding: Union[int, Tuple[int, ...], str] = 1,
        dilation: Union[int, Tuple[int, ...]] = 1,
        bias: bool = False,
        dim: int = 2,
        norm: str = 'batch',
        activation: str = 'relu',
        dropout: float = 0.0,
        use_res: bool = True,
    ):
        '''
        Initializes DepthwiseSeparableConv.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size: Kernel size.
            stride: Stride.
            padding: Padding.
            dilation: Dilation factor.
            bias (bool): Whether to use bias.
            dim (int): Convolution dimension (1, 2, 3).
            norm (str): Normalization type.
            activation (str): Activation function type.
            dropout (float): Dropout probability.
            use_res (bool): Whether to use residual connection when input/output channels match and stride is 1.
        '''
        super().__init__()

        self.depthwise = ConvBlock(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
            dim=dim,
            norm=norm,
            activation=activation,
            dropout=0.0
        )

        self.pointwise = ConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
            dim=dim,
            norm=norm,
            activation=activation,
            dropout=dropout
        )

        self.use_res = use_res and (in_channels == out_channels) and (stride == 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Forward pass.
        '''
        identity = x
        
        out = self.depthwise(x)
        out = self.pointwise(out)

        if self.use_res:
            out += identity
            
        return out
