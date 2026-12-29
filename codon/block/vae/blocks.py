'''Reusable causal residual and upsampling blocks with streaming state.

These blocks are the parameterizable building blocks behind causal waveform
autoencoders (for example :class:`codon.block.vae.CausalAudioVAE`).
All structural options are constructor arguments: nothing about the channel
widths, kernel sizes, dilations, activation, normalization, dropouts or
number of residual blocks is fixed.
'''

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from codon.base import BasicModel

from codon.block.activation import SiLU, get_activation
from codon.ops.audio import try_channel_norm
from codon.block.norm import LayerNorm

from .audio_features import AudioCausalConv
from codon.block.conv.causal import (
    CausalConvState,
    CausalConvTranspose,
    CausalConvTransposeState,
)


@dataclass
class CausalUpsampleState:
    '''Streaming state for :class:`CausalUpsampleBlock`.

    Attributes:
        up (CausalConvTransposeState): State of the transposed convolution.
        res (List[CausalConvState]): One state per causal residual block.
    '''
    up: CausalConvTransposeState
    res: List[CausalConvState] = field(default_factory=list)

    def reset(self) -> 'CausalUpsampleState':
        '''Resets all nested streaming states.'''
        self.up.reset()
        for state in self.res:
            state.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> 'CausalUpsampleState':
        '''Moves all nested histories to a device / dtype.'''
        self.up.to(device=device, dtype=dtype)
        for state in self.res:
            state.to(device=device, dtype=dtype)
        return self


class CausalResidualBlock(BasicModel):
    '''Causal convolution residual block with channel-first normalization.

    The residual branch is ``conv -> norm -> activation -> dropout``; the
    identity path is ``x + residual_scale * branch``. With streaming ``state``
    supplied the causal convolution consumes the next chunk and returns the
    matching new output frames.

    Args:
        channels (int): Number of input / output channels.
        kernel_size (int or tuple, optional): Convolution kernel size(s). Defaults to 3.
        dilation (int or tuple, optional): Dilation factor(s). Defaults to 1.
        groups (int, optional): Number of grouped channels. Defaults to 1.
        bias (bool, optional): Whether the causal convolution has a bias term. Defaults to True.
        weight_norm (bool, optional): Whether to apply weight normalization
            via parametrizations. Defaults to False.
        dropout (float, optional): Dropout probability on the residual branch. Defaults to 0.0.
        activation (str, optional): Activation name from ``get_activation``
            (or None for no activation). Defaults to 'silu'.
        norm_eps (float, optional): LayerNorm epsilon. Defaults to 1e-6.
        residual_scale (float, optional): Scale applied to the residual branch. Defaults to 1.0.
        dim (int, optional): Convolution dimensionality (1, 2 or 3). Defaults to 1.

    Attributes:
        conv (CausalConv): Causal convolution.
        norm (LayerNorm): Channel-first LayerNorm.
        act (nn.Module, optional): Activation module.
        dropout (nn.Module): Dropout layer (Identity when dropout == 0).
    '''

    def __init__(
        self,
        channels: int,
        kernel_size: Union[int, Tuple[int, ...]] = 3,
        dilation: Union[int, Tuple[int, ...]] = 1,
        groups: int = 1,
        bias: bool = True,
        weight_norm: bool = False,
        dropout: float = 0.0,
        activation: Optional[str] = 'silu',
        norm_eps: float = 1e-6,
        residual_scale: float = 1.0,
        dim: int = 1,
    ):
        super().__init__()
        self.channels = channels
        self.dim = dim
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.weight_norm = weight_norm
        self.dropout_p = dropout
        self.activation = activation
        self.norm_eps = norm_eps
        self.residual_scale = residual_scale
        self.conv = AudioCausalConv(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=groups,
            norm=None,
            activation=None,
            use_res=False,
            dropout=0.0,
            stride=1,
            bias=bias,
            weight_norm=weight_norm,
            dim=dim,
        )
        self.norm = LayerNorm(channels, eps=norm_eps, channel_first=True)
        self.act = None if activation is None else get_activation(activation)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalConvState:
        '''Allocates a streaming state for a new sequence.'''
        return self.conv.init_state(batch_size, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConvState] = None,
    ) -> torch.Tensor:
        '''Forward pass; ``state`` enables chunked streaming along the last axis.'''
        y = self.conv(x, state=state)
        if type(self.act) is SiLU and isinstance(self.dropout, nn.Identity):
            fused = try_channel_norm(y, self.norm, x, self.residual_scale)
            if fused is not None:
                return fused
        y = self.norm(y)
        if self.act is not None:
            y = self.act(y)
        y = self.dropout(y)
        return x + self.residual_scale * y


class CausalUpsampleBlock(BasicModel):
    '''Causal transposed-convolution upsampling followed by residual blocks.

    The block first applies a causal transposed convolution, channel-first
    LayerNorm, activation and optional dropout, then a configurable number of
    :class:`CausalResidualBlock` layers. Both the upsampling and residual
    stages accept streaming state so arbitrary chunks of a sequence can be
    processed with results identical to a full-sequence evaluation.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        stride (int or tuple): Upsampling stride(s).
        num_res_blocks (int, optional): Number of residual blocks. Defaults to 0.
        kernel_size (int or tuple, optional): Kernel size(s) of the residual convolutions. Defaults to 3.
        dilation (int or tuple, optional): Dilation factor(s) of residual convolutions. Defaults to 1.
        groups (int, optional): Groups of residual convolutions. Defaults to 1.
        bias (bool, optional): Bias of residual convolutions. Defaults to True.
        weight_norm (bool, optional): Weight norm of residual convolutions. Defaults to False.
        dropout (float, optional): Dropout probability. Defaults to 0.0.
        activation (str, optional): Activation name (or None). Defaults to 'silu'.
        norm_eps (float, optional): LayerNorm epsilon. Defaults to 1e-6.
        upsample_kernel_size (int or tuple, optional): Kernel size of the
            transposed convolution. Defaults to ``2 * stride`` per axis.
        upsample_dilation (int or tuple, optional): Dilation of the transposed convolution. Defaults to 1.
        upsample_groups (int, optional): Groups of the transposed convolution. Defaults to 1.
        upsample_bias (bool, optional): Bias of the transposed convolution. Defaults to True.
        upsample_weight_norm (bool, optional): Weight norm of the transposed convolution. Defaults to False.
        residual_scale (float, optional): Scale of each residual branch. Defaults to 1.0.
        dim (int, optional): Convolution dimensionality (1, 2 or 3). Defaults to 1.
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Union[int, Tuple[int, ...]],
        num_res_blocks: int = 0,
        kernel_size: Union[int, Tuple[int, ...]] = 3,
        dilation: Union[int, Tuple[int, ...]] = 1,
        groups: int = 1,
        bias: bool = True,
        weight_norm: bool = False,
        dropout: float = 0.0,
        activation: Optional[str] = 'silu',
        norm_eps: float = 1e-6,
        upsample_kernel_size: Union[int, Tuple[int, ...]] = None,
        upsample_dilation: Union[int, Tuple[int, ...]] = 1,
        upsample_groups: int = 1,
        upsample_bias: bool = True,
        upsample_weight_norm: bool = False,
        residual_scale: float = 1.0,
        dim: int = 1,
    ):
        super().__init__()
        if not isinstance(num_res_blocks, int) or isinstance(num_res_blocks, bool) or num_res_blocks < 0:
            raise ValueError(f'num_res_blocks must be a non-negative int, got {num_res_blocks!r}')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.num_res_blocks = num_res_blocks
        self.dim = dim
        self.up = CausalConvTranspose(
            in_channels,
            out_channels,
            stride=stride,
            kernel_size=upsample_kernel_size,
            dilation=upsample_dilation,
            groups=upsample_groups,
            bias=upsample_bias,
            weight_norm=upsample_weight_norm,
            dim=dim,
        )
        self.norm = LayerNorm(out_channels, eps=norm_eps, channel_first=True)
        self.act = None if activation is None else get_activation(activation)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.res_blocks = nn.ModuleList([
            CausalResidualBlock(
                out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                groups=groups,
                bias=bias,
                weight_norm=weight_norm,
                dropout=dropout,
                activation=activation,
                norm_eps=norm_eps,
                residual_scale=residual_scale,
                dim=dim,
            )
            for _ in range(num_res_blocks)
        ])

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalUpsampleState:
        '''Allocates a streaming state for a new sequence.'''
        if device is None or dtype is None:
            parameter = next(self.parameters())
            if device is None:
                device = parameter.device
            if dtype is None:
                dtype = parameter.dtype
        return CausalUpsampleState(
            up=self.up.init_state(batch_size, device=device, dtype=dtype),
            res=[
                block.conv.init_state(batch_size, device=device, dtype=dtype)
                for block in self.res_blocks
            ],
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalUpsampleState] = None,
    ) -> torch.Tensor:
        '''Forward pass; ``state`` enables chunked streaming along the last axis.'''
        if state is not None:
            if not isinstance(state, CausalUpsampleState):
                raise TypeError(f'state must be CausalUpsampleState, got {type(state).__name__}')
            if len(state.res) != len(self.res_blocks):
                raise ValueError('upsample stream state does not match this block')
        x = self.up(x, state=None if state is None else state.up)
        fused = try_channel_norm(x, self.norm) if type(self.act) is SiLU else None
        if fused is None:
            x = self.norm(x)
            if self.act is not None:
                x = self.act(x)
        else:
            x = fused
        x = self.dropout(x)
        for index, block in enumerate(self.res_blocks):
            x = block(
                x,
                state=None if state is None else state.res[index],
            )
        return x
