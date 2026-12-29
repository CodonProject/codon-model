from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel
import math
from .block import ConvBlock


@dataclass
class CausalConvState:
    '''Streaming state for :class:`CausalConv`.

    Attributes:
        history (torch.Tensor, optional): Cached inputs needed for the causal
            (left) padding along the last spatial axis. For ``dim=1`` the shape
            is ``[Batch, in_channels, padding]``. For higher dimensions it is
            ``[Batch, in_channels, *spatial_dims_before_last, padding]`` and is
            allocated lazily on the first streaming call (``None`` until then).
        total (int): Number of input steps along the causal (last) axis
            consumed by the stream so far.
        batch_size (int, optional): Batch size recorded by ``init_state``.
    '''
    history: Optional[torch.Tensor] = None
    total: int = 0
    batch_size: Optional[int] = None

    def reset(self) -> 'CausalConvState':
        '''Resets the state to the beginning of a sequence.'''
        if self.history is not None:
            self.history.zero_()
        self.total = 0
        return self

    def to(self, device: Optional[torch.device] = None,
           dtype: Optional[torch.dtype] = None) -> 'CausalConvState':
        '''Moves the cached history to a device / dtype.'''
        if self.history is not None:
            self.history = self.history.to(device=device, dtype=dtype)
        return self


@dataclass
class CausalConvTransposeState:
    '''Streaming state for :class:`CausalConvTranspose`.

    Attributes:
        history (torch.Tensor, optional): Previous input frames required for
            the overlap of the transposed convolution along the last spatial
            axis. For ``dim=1`` the shape is
            ``[Batch, in_channels, history_frames]``; for ``dim>1`` it is
            ``[Batch, in_channels, *spatial_dims_before_last, history_frames]``
            and is allocated lazily on the first streaming call.
        total (int): Number of input frames consumed along the last spatial axis.
        batch_size (int, optional): Batch size recorded by ``init_state``.
        tail (torch.Tensor, optional): Cached future overlap of already
            consumed frames, shape
            ``[Batch, out_channels, *out_spatial, output_overlap]``. It lets
            streaming run the transposed convolution only on the new chunk
            instead of recomputing it on the cached history as well. Allocated
            lazily for ``dim > 1``.
    '''
    history: Optional[torch.Tensor] = None
    total: int = 0
    batch_size: Optional[int] = None
    tail: Optional[torch.Tensor] = None

    def reset(self) -> 'CausalConvTransposeState':
        '''Resets the state to the beginning of a sequence.'''
        if self.history is not None:
            self.history.zero_()
        if self.tail is not None:
            self.tail.zero_()
        self.total = 0
        return self

    def to(self, device: Optional[torch.device] = None,
           dtype: Optional[torch.dtype] = None) -> 'CausalConvTransposeState':
        '''Moves the cached history to a device / dtype.'''
        if self.history is not None:
            self.history = self.history.to(device=device, dtype=dtype)
        if self.tail is not None:
            self.tail = self.tail.to(device=device, dtype=dtype)
        return self


def calculate_causal_layer(step: int, kernel_size: int = 3) -> Tuple[int, int]:
    '''
    Calculates the required number of layers and receptive field for causal convolution.

    Args:
        step (int): Target sequence length or number of time steps.
        kernel_size (int, optional): Kernel size. Defaults to 3.

    Returns:
        tuple[int, int]:
            - L (int): Required number of layers.
            - R (int): Final receptive field size.

    Raises:
        ValueError: If kernel_size <= 1.
    '''
    if kernel_size <= 1:
        raise ValueError('kernel_size must be greater than 1')
    L = math.ceil(math.log2((step - 1) / (kernel_size - 1) + 1))
    R = 1 + (kernel_size - 1) * (2 ** L - 1)
    return int(L), R


def _positive_int_tuple(
    value: Union[int, Tuple[int, ...]],
    dim: int,
    name: str,
) -> Tuple[int, ...]:
    '''Normalizes a positive int / tuple of ints to a tuple of length ``dim``.'''
    if isinstance(value, int) and not isinstance(value, bool):
        values = (value,) * dim
    elif isinstance(value, (tuple, list)) and len(value) == dim:
        values = tuple(value)
    else:
        raise ValueError(
            f'{name} must be a positive int or a tuple of {dim} positive ints, '
            f'got {value!r}'
        )
    if any(
        not isinstance(v, int) or isinstance(v, bool) or v <= 0
        for v in values
    ):
        raise ValueError(
            f'{name} must contain positive ints, got {value!r}'
        )
    return values


class CausalConv(BasicModel):
    '''
    Causal N-D Convolution layer (1D / 2D / 3D), with streaming state.

    Causal zero padding is applied to the left of every spatial axis. For
    ``dim=1`` the input is ``[Batch, in_channels, Length]`` and the output at
    time ``t`` only sees inputs at positions ``<= t``. For ``dim=2`` the input
    is ``[Batch, in_channels, Height, Width]`` and causal padding is applied
    to the left of both axes (top and left); for ``dim=3`` the input is
    ``[Batch, in_channels, Depth, Height, Width]`` and all three spatial axes
    are padded causally.

    Streaming chunks are split along the **last** spatial axis (time for 1D,
    width for 2D/3D); all preceding spatial axes must keep the same size in
    every chunk. The output spatial shape for each axis ``i`` is
    ``ceil(size_i / stride_i)``; ``use_res=True`` requires every stride to be 1.

    Attributes:
        dim (int): Convolution dimensionality (1, 2 or 3).
        block (ConvBlock): Main convolution block (Conv-Norm-Act-Dropout).
        downsample (ConvBlock, optional): 1x1 residual projection.
        padding (int or tuple): Causal left padding per spatial axis.
        use_res (bool): Whether residual connection is enabled.
        kernel_size (int or tuple): Kernel size(s).
        stride (int or tuple): Stride(s).
        dilation (int or tuple): Dilation(s).
        weight_norm (bool): Whether weight normalization is enabled.
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, ...]] = 3,
        dilation: Union[int, Tuple[int, ...]] = 1,
        groups: int = 1,
        norm: str = None,
        activation: str = 'leaky_relu',
        leaky_relu: float = 0.1,
        use_res: bool = True,
        dropout: float = 0.2,
        stride: Union[int, Tuple[int, ...]] = 1,
        bias: bool = True,
        weight_norm: bool = True,
        dim: int = 1,
    ):
        '''
        Initializes the CausalConv module.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size (int or tuple, optional): Kernel size. Defaults to 3.
            dilation (int or tuple, optional): Dilation factor. Defaults to 1.
            groups (int, optional): Number of grouped channels. Defaults to 1.
            norm (str, optional): Normalization type. Defaults to None.
            activation (str, optional): Activation function type. Defaults to 'leaky_relu'.
            leaky_relu (float, optional): Negative slope for LeakyReLU (only valid when activation='leaky_relu'). Defaults to 0.1.
            use_res (bool, optional): Whether to use residual connection. Defaults to True.
            dropout (float, optional): Dropout probability. Defaults to 0.2.
            stride (int or tuple, optional): Convolution stride. Streaming output frames are
                aligned to global frame indices ``j = 0, 1, ...`` where frame ``j``
                ends at input position ``j * stride`` along the last spatial axis.
                Defaults to 1.
            bias (bool, optional): Whether the convolution has a bias term. Defaults to True.
            weight_norm (bool, optional): Whether to apply weight normalization to the
                convolution. Defaults to True (existing behavior).
            dim (int, optional): Convolution dimensionality: 1, 2 or 3. Defaults to 1.
        '''
        super().__init__()

        if not isinstance(dim, int) or isinstance(dim, bool) or dim not in (1, 2, 3):
            raise ValueError(f'dim must be 1, 2 or 3, got {dim!r}')

        self.dim = dim
        self._kernel_size = _positive_int_tuple(kernel_size, dim, 'kernel_size')
        self._stride = _positive_int_tuple(stride, dim, 'stride')
        self._dilation = _positive_int_tuple(dilation, dim, 'dilation')
        self._padding = tuple(
            (k - 1) * d for k, d in zip(self._kernel_size, self._dilation)
        )
        pad_args = [0, 0]
        for axis in range(dim - 2, -1, -1):
            pad_args.extend((self._padding[axis], 0))
        self._axis_pad_args = tuple(pad_args) if any(pad_args) else None

        self.kernel_size = self._kernel_size[0] if dim == 1 else self._kernel_size
        self.stride = self._stride[0] if dim == 1 else self._stride
        self.dilation = self._dilation[0] if dim == 1 else self._dilation
        self.padding = self._padding[0] if dim == 1 else self._padding
        if use_res and any(s != 1 for s in self._stride):
            raise ValueError(
                'use_res=True requires stride=1 on every axis '
                '(residual and output lengths must match)'
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        if not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0:
            raise ValueError(f'groups must be a positive int, got {groups!r}')
        self.groups = groups
        self.weight_norm = bool(weight_norm)
        self.use_res = use_res

        self.block = ConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self._kernel_size,
            stride=self._stride,
            padding=0,
            dilation=self._dilation,
            groups=groups,
            dim=dim,
            norm=norm,
            activation=activation,
            dropout=dropout,
            leaky_relu=leaky_relu,
            bias=bias,
        )

        if self.weight_norm:
            self.block.conv = nn.utils.parametrizations.weight_norm(self.block.conv)

        self.downsample = None
        if use_res and in_channels != out_channels:
            self.downsample = ConvBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                padding=0,
                dim=dim,
                norm=None,
                activation=None,
                dropout=0.0,
            )

    def _forward_chunk(
        self,
        x: torch.Tensor,
        history: Optional[torch.Tensor],
        total: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], int]:
        '''Runs one chunk with causal-conv alignment across arbitrary strides.

        For a stride ``s`` along the last spatial axis, full-sequence output
        frame ``j`` ends at input position ``j * s``. Concatenating the cached
        ``padding_last`` samples with the new chunk and slicing at
        ``delta = (-total) % s`` aligns every produced output frame to the
        global stride grid, so arbitrary chunk boundaries never change the
        result.
        '''
        batch, channels = x.shape[0], x.shape[1]
        if channels != self.in_channels:
            raise ValueError(
                f'expected {self.in_channels} input channels, got {channels}'
            )
        length = x.shape[-1]
        padding_last = self._padding[-1]
        if padding_last > 0:
            expected_history_shape = (
                batch, channels, *x.shape[2:-1], padding_last,
            )
            if history is None:
                history = x.new_zeros(expected_history_shape)
            elif tuple(history.shape) != expected_history_shape:
                raise ValueError(
                    f'state history shape must be {expected_history_shape}, '
                    f'got {tuple(history.shape)}'
                )
            elif history.device != x.device or history.dtype != x.dtype:
                history = history.to(device=x.device, dtype=x.dtype)
            full = torch.cat((history, x), dim=-1)
        else:
            full = x

        new_history = full[..., -padding_last:] if padding_last > 0 else None

        # Causal left padding on the non-streamed spatial axes. F.pad orders
        # pairs from the last axis backwards: the last spatial axis is handled
        # by ``history`` above, then remaining axes get left padding.
        if self._axis_pad_args is not None:
            full = F.pad(full, self._axis_pad_args)

        stride_last = self._stride[-1]
        old_frames = (total + stride_last - 1) // stride_last
        new_frames = (total + length + stride_last - 1) // stride_last
        if new_frames > old_frames:
            delta = (-total) % stride_last
            segment = full[..., delta:] if delta else full
            out = self.block(segment)
            expected = new_frames - old_frames
            if out.shape[-1] != expected:
                raise RuntimeError(
                    f'internal causal chunk mismatch: expected {expected} frames, '
                    f'got {out.shape[-1]}'
                )
        else:
            spatial_out = tuple(
                (size + s - 1) // s
                for size, s in zip(x.shape[2:-1], self._stride[:-1])
            )
            out = x.new_empty(
                (batch, self.out_channels, *spatial_out, 0)
            )

        if self.use_res:
            residual = x
            if self.downsample is not None:
                residual = self.downsample(residual)
            out = out + residual

        return out, new_history, total + length

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalConvState:
        '''Allocates a zero-initialized streaming state for a new sequence.

        For ``dim=1`` the history buffer is allocated immediately; for
        ``dim>1`` it is allocated lazily on the first chunk (the trailing
        spatial shape is required to size it).
        '''
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError(f'batch_size must be a positive int, got {batch_size!r}')
        weight = self.block.conv.weight
        if device is None:
            device = weight.device
        if dtype is None:
            dtype = weight.dtype
        history = None
        if self.dim == 1:
            history = torch.zeros(
                batch_size, self.in_channels, self._padding[-1],
                device=device, dtype=dtype,
            )
        return CausalConvState(
            history=history, total=0, batch_size=batch_size,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConvState] = None,
    ) -> torch.Tensor:
        '''
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor with shape
                ``[Batch, in_channels, *spatial_dims]``. Its number of
                dimensions must be ``dim + 2``.
            state (CausalConvState, optional): Streaming state. When given, the
                input is treated as the next chunk along the last spatial axis
                of the same sequence and the state is updated in place. When
                omitted, this is a stateless (full-sequence) forward call.

        Returns:
            torch.Tensor: Output tensor ``[Batch, out_channels, *ceil(spatial_dims / stride)]``.
        '''
        if x.ndim != self.dim + 2:
            raise ValueError(
                f'expected {self.dim + 2}D input '
                f'[Batch, Channels, *Spatial], got {tuple(x.shape)}'
            )
        if state is None:
            if x.shape[-1] == 0:
                spatial_out = tuple(
                    (size + s - 1) // s
                    for size, s in zip(x.shape[2:-1], self._stride[:-1])
                )
                return x.new_empty(
                    (x.shape[0], self.out_channels, *spatial_out, 0)
                )
            out, _, _ = self._forward_chunk(x, None, 0)
            return out
        if not isinstance(state, CausalConvState):
            raise TypeError(
                f'state must be CausalConvState, got {type(state).__name__}'
            )
        if state.total < 0:
            raise ValueError(f'state.total must be non-negative, got {state.total}')
        if state.batch_size is not None and state.batch_size != x.shape[0]:
            raise ValueError(
                f'state batch size is {state.batch_size}, got input batch size {x.shape[0]}'
            )
        out, new_history, new_total = self._forward_chunk(
            x, state.history, state.total
        )
        if state.history is not None or self._padding[-1] > 0:
            state.history = (
                None if new_history is None else new_history.detach()
            )
        state.total = new_total
        return out

    @staticmethod
    def auto_block(
        in_channels: int,
        out_channels: int,
        step: int,
        kernel_size: int = 3,
        norm: str = None,
        activation: str = 'leaky_relu',
        leaky_relu: float = 0.1,
        use_res: bool = True,
        dropout: float = 0.2,
        dim: int = 1,
    ) -> nn.Sequential:
        '''
        Automatically builds multiple causal convolution blocks to cover the specified time steps.

        Automatically calculates the required number of layers and dilation factors based on the target step,
        constructing an nn.Sequential model. Dilation factors grow exponentially with layers (1, 2, 4, 8, ...).

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            step (int): Target time steps to cover (receptive field).
            kernel_size (int, optional): Kernel size. Defaults to 3.
            norm (str, optional): Normalization type. Defaults to None.
            activation (str, optional): Activation function type. Defaults to 'leaky_relu'.
            leaky_relu (float, optional): Negative slope for LeakyReLU. Defaults to 0.1.
            use_res (bool, optional): Whether to use residual connection. Defaults to True.
            dropout (float, optional): Dropout probability. Defaults to 0.2.
            dim (int, optional): Convolution dimensionality (1, 2 or 3). Defaults to 1.

        Returns:
            nn.Sequential: A sequential model containing multiple CausalConv layers.
        '''
        layers, _ = calculate_causal_layer(step, kernel_size)
        model = []
        for i in range(layers):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else out_channels

            model.append(CausalConv(
                in_channels=in_ch,
                out_channels=out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                norm=norm,
                activation=activation,
                leaky_relu=leaky_relu,
                use_res=use_res,
                dropout=dropout,
                dim=dim,
            ))

        return nn.Sequential(*model)

    @staticmethod
    def manual_block(
        in_channels: int,
        num_channels: List[int],
        kernel_size: int = 3,
        norm: str = None,
        activation: str = 'leaky_relu',
        leaky_relu: float = 0.1,
        use_res: bool = True,
        dropout: float = 0.2,
        dim: int = 1,
    ) -> nn.Sequential:
        '''
        Manually builds multiple causal convolution blocks based on the provided list of channels.

        Args:
            in_channels (int): Number of input channels.
            num_channels (List[int]): List of output channels for each layer.
            kernel_size (int, optional): Kernel size. Defaults to 3.
            norm (str, optional): Normalization type. Defaults to None.
            activation (str, optional): Activation function type. Defaults to 'leaky_relu'.
            leaky_relu (float, optional): Negative slope for LeakyReLU. Defaults to 0.1.
            use_res (bool, optional): Whether to use residual connection. Defaults to True.
            dropout (float, optional): Dropout probability. Defaults to 0.2.
            dim (int, optional): Convolution dimensionality (1, 2 or 3). Defaults to 1.

        Returns:
            nn.Sequential: A sequential model containing multiple CausalConv layers.
        '''
        layers = []
        for i in range(len(num_channels)):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]

            layers.append(CausalConv(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                dilation=dilation,
                norm=norm,
                activation=activation,
                leaky_relu=leaky_relu,
                use_res=use_res,
                dropout=dropout,
                dim=dim,
            ))

        return nn.Sequential(*layers)


class CausalConvTranspose(BasicModel):
    '''Causal N-D transposed convolution with optional streaming state.

    This is the causal counterpart of a strided causal convolution: each input
    frame at global index ``i`` along the last spatial axis expands to output
    positions starting at ``i * stride_last``, and the trailing tail beyond
    ``input_frames * stride_last`` is cropped. The output is also cropped along
    the preceding spatial axes to ``input_size * stride``. Streaming uses
    :class:`CausalConvTransposeState` to keep the last
    ``history_frames = floor(dilation_last * (kernel_last - 1) / stride_last)``
    input frames along the last spatial axis. For any chunking of that axis
    (with preceding spatial axes held fixed), the concatenated streaming
    outputs are identical to a single full-sequence call (in eval mode with
    deterministic layers).

    Attributes:
        conv (nn.ConvTranspose1d/2d/3d): Underlying transposed convolution
            (weight normalization via parametrizations when enabled).
        dim (int): Convolution dimensionality (1, 2 or 3).
        stride (int or tuple): Output stride(s).
        kernel_size (int or tuple): Kernel size(s).
        dilation (int or tuple): Dilation factor(s).
        history_frames (int): Number of past input frames kept in the state.
        output_overlap (int): Number of output samples produced by already
            consumed frames that spill past the current chunk boundary
            (``dilation_last * (kernel_size_last - 1) - (stride_last - 1)``).
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Union[int, Tuple[int, ...]],
        kernel_size: Union[int, Tuple[int, ...]] = None,
        dilation: Union[int, Tuple[int, ...]] = 1,
        groups: int = 1,
        bias: bool = True,
        weight_norm: bool = False,
        dim: int = 1,
    ):
        '''
        Initializes the CausalConvTranspose module.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            stride (int or tuple): Upsampling stride(s).
            kernel_size (int or tuple, optional): Kernel size(s). Defaults to
                ``2 * stride`` per axis.
            dilation (int or tuple, optional): Dilation factor(s). Defaults to 1.
            groups (int, optional): Number of grouped channels. Defaults to 1.
            bias (bool, optional): Whether the transposed convolution has a bias
                term. Defaults to True.
            weight_norm (bool, optional): Whether to apply weight normalization
                via parametrizations. Defaults to False.
            dim (int, optional): Convolution dimensionality: 1, 2 or 3.
                Defaults to 1.
        '''
        super().__init__()

        if not isinstance(dim, int) or isinstance(dim, bool) or dim not in (1, 2, 3):
            raise ValueError(f'dim must be 1, 2 or 3, got {dim!r}')

        self.dim = dim
        self._stride = _positive_int_tuple(stride, dim, 'stride')
        if kernel_size is None:
            self._kernel_size = tuple(2 * s for s in self._stride)
        else:
            self._kernel_size = _positive_int_tuple(
                kernel_size, dim, 'kernel_size',
            )
        self._dilation = _positive_int_tuple(dilation, dim, 'dilation')
        for axis, (k, s, d) in enumerate(zip(
            self._kernel_size, self._stride, self._dilation,
        )):
            if d * (k - 1) + 1 < s:
                raise ValueError(
                    'dilation * (kernel_size - 1) + 1 must be >= stride so '
                    'that each input frame covers its full output stride '
                    f'(axis {axis}: dilation={d}, kernel_size={k}, '
                    f'stride={s})'
                )
        if not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0:
            raise ValueError(f'groups must be a positive int, got {groups!r}')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = self._stride[0] if dim == 1 else self._stride
        self.kernel_size = (
            self._kernel_size[0] if dim == 1 else self._kernel_size
        )
        self.dilation = (
            self._dilation[0] if dim == 1 else self._dilation
        )
        self.groups = groups
        self.weight_norm = bool(weight_norm)
        self.history_frames = (
            (self._kernel_size[-1] - 1) * self._dilation[-1]
        ) // self._stride[-1]
        self.output_overlap = (
            (self._kernel_size[-1] - 1) * self._dilation[-1]
            - (self._stride[-1] - 1)
        )

        conv_cls = (
            nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
        )[dim - 1]
        self.conv = conv_cls(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self._kernel_size,
            stride=self._stride,
            padding=0,
            dilation=self._dilation,
            groups=groups,
            bias=bias,
        )
        if self.weight_norm:
            self.conv = nn.utils.parametrizations.weight_norm(self.conv)

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalConvTransposeState:
        '''Allocates a zero-initialized streaming state for a new sequence.

        For ``dim=1`` the history buffer is allocated immediately; for
        ``dim>1`` it is allocated lazily on the first chunk (the trailing
        spatial shape is required to size it).
        '''
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError(f'batch_size must be a positive int, got {batch_size!r}')
        weight = self.conv.weight
        if device is None:
            device = weight.device
        if dtype is None:
            dtype = weight.dtype
        history = None
        if self.dim == 1:
            history = torch.zeros(
                batch_size, self.in_channels, self.history_frames,
                device=device, dtype=dtype,
            )
        tail = None
        if self.dim == 1 and self.output_overlap > 0:
            tail = torch.zeros(
                batch_size, self.out_channels, self.output_overlap,
                device=device, dtype=dtype,
            )
        return CausalConvTransposeState(
            history=history, total=0, batch_size=batch_size, tail=tail,
        )

    def _forward_stateless(self, x: torch.Tensor) -> torch.Tensor:
        '''Full-sequence forward without streaming state.'''
        batch, channels = x.shape[0], x.shape[1]
        if channels != self.in_channels:
            raise ValueError(
                f'expected {self.in_channels} input channels, got {channels}'
            )
        length = x.shape[-1]
        other_shape = x.shape[2:-1]
        out_spatial = tuple(
            size * stride
            for size, stride in zip(other_shape, self._stride[:-1])
        )
        if length == 0:
            return x.new_empty((batch, self.out_channels, *out_spatial, 0))
        out = self.conv(x)
        if self.dim > 1:
            for axis, size in enumerate(out_spatial, start=2):
                out = out.narrow(axis, 0, size)
        out = out.narrow(-1, 0, length * self._stride[-1])
        expected_shape = (
            batch, self.out_channels, *out_spatial,
            length * self._stride[-1],
        )
        if tuple(out.shape) != expected_shape:
            raise RuntimeError(
                'internal causal transpose chunk mismatch: expected '
                f'{expected_shape}, got {tuple(out.shape)}'
            )
        return out

    def _forward_chunk_stream(
        self,
        x: torch.Tensor,
        history: Optional[torch.Tensor],
        tail: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        '''One streaming chunk using the cached future overlap.

        Instead of re-running the transposed convolution on the cached input
        history, it runs only on the new chunk and adds the cached ``tail`` of
        previous frames at the chunk start. The new tail is the chunk's own
        future overlap plus the unconsumed remainder of the old tail.
        '''
        batch, channels = x.shape[0], x.shape[1]
        if channels != self.in_channels:
            raise ValueError(
                f'expected {self.in_channels} input channels, got {channels}'
            )
        length = x.shape[-1]
        other_shape = x.shape[2:-1]
        out_spatial = tuple(
            size * stride
            for size, stride in zip(other_shape, self._stride[:-1])
        )
        frames = self.history_frames
        overlap = self.output_overlap
        stride_last = self._stride[-1]

        # Keep ``history`` for state inspection and compatibility; the
        # streaming computation itself uses the cached output ``tail``.
        if frames > 0:
            expected_history_shape = (batch, channels, *other_shape, frames)
            if history is None:
                history = x.new_zeros(expected_history_shape)
            elif tuple(history.shape) != expected_history_shape:
                raise ValueError(
                    f'state history shape must be {expected_history_shape}, '
                    f'got {tuple(history.shape)}'
                )
            elif history.device != x.device or history.dtype != x.dtype:
                history = history.to(device=x.device, dtype=x.dtype)
        elif history is not None and history.numel() > 0:
            raise ValueError(
                'expected empty state history for history_frames=0, '
                f'got {tuple(history.shape)}'
            )
        else:
            history = None

        if overlap > 0:
            expected_tail_shape = (
                batch, self.out_channels, *out_spatial, overlap,
            )
            if tail is None:
                tail = x.new_zeros(expected_tail_shape)
            elif tuple(tail.shape) != expected_tail_shape:
                raise ValueError(
                    f'state tail shape must be {expected_tail_shape}, '
                    f'got {tuple(tail.shape)}'
                )
            elif tail.device != x.device or tail.dtype != x.dtype:
                tail = tail.to(device=x.device, dtype=x.dtype)
        else:
            if tail is not None and tail.numel() > 0:
                raise ValueError(
                    'expected empty state tail for output_overlap=0, '
                    f'got {tuple(tail.shape)}'
                )
            tail = None

        if length == 0:
            return (
                x.new_empty((batch, self.out_channels, *out_spatial, 0)),
                history if frames > 0 else None,
                tail,
            )

        if frames > 0:
            if length >= frames:
                new_history = x[..., length - frames:]
            else:
                new_history = torch.cat(
                    (history[..., length:], x), dim=-1,
                )
        else:
            new_history = None

        full_out = self.conv(x)
        if self.dim > 1:
            for axis, size in enumerate(out_spatial, start=2):
                full_out = full_out.narrow(axis, 0, size)
        out_len = length * stride_last

        if overlap == 0:
            new_tail = None
            out = full_out.narrow(-1, 0, out_len)
        else:
            if full_out.shape[-1] != out_len + overlap:
                raise RuntimeError(
                    'internal causal transpose chunk mismatch: expected last '
                    f'axis {out_len + overlap}, got {full_out.shape[-1]}'
                )
            bias = getattr(self.conv, 'bias', None)
            bias_view = (
                None if bias is None
                else bias.view(1, -1, *([1] * self.dim))
            )
            if out_len >= overlap:
                out = full_out.narrow(-1, 0, out_len).clone()
                out[..., :overlap] = out[..., :overlap] + tail
                new_tail = (
                    full_out.narrow(-1, out_len, overlap) - bias_view
                    if bias_view is not None
                    else full_out.narrow(-1, out_len, overlap).clone()
                )
            else:
                out = (
                    full_out.narrow(-1, 0, out_len)
                    + tail.narrow(-1, 0, out_len)
                )
                new_tail = (
                    full_out.narrow(-1, out_len, overlap) - bias_view
                    if bias_view is not None
                    else full_out.narrow(-1, out_len, overlap).clone()
                )
                remaining = overlap - out_len
                new_tail[..., :remaining] = (
                    new_tail[..., :remaining] + tail[..., out_len:]
                )

        expected_shape = (
            batch, self.out_channels, *out_spatial, out_len,
        )
        if tuple(out.shape) != expected_shape:
            raise RuntimeError(
                'internal causal transpose chunk mismatch: expected '
                f'{expected_shape}, got {tuple(out.shape)}'
            )
        return out, new_history, new_tail

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConvTransposeState] = None,
    ) -> torch.Tensor:
        '''
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor with shape
                ``[Batch, in_channels, *spatial_dims]`` and ``dim + 2``
                dimensions.
        state (CausalConvTransposeState, optional): Streaming state. When
            given, ``x`` is the next chunk along the last spatial axis of
            the same sequence, and the state is updated in place with the
            last ``history_frames`` input frames and the cached output
            overlap. Streaming runs the transposed convolution only on ``x``
            and adds the cached overlap, avoiding recomputation of the
            history frames. When omitted, this is a stateless full-sequence
            call.

        Returns:
            torch.Tensor: Output
                ``[Batch, out_channels, *spatial_dims * stride]``.
        '''
        if x.ndim != self.dim + 2:
            raise ValueError(
                f'expected {self.dim + 2}D input '
                f'[Batch, Channels, *Spatial], got {tuple(x.shape)}'
            )
        if state is None:
            return self._forward_stateless(x)
        if not isinstance(state, CausalConvTransposeState):
            raise TypeError(
                f'state must be CausalConvTransposeState, '
                f'got {type(state).__name__}'
            )
        if state.total < 0:
            raise ValueError(f'state.total must be non-negative, got {state.total}')
        if state.batch_size is not None and state.batch_size != x.shape[0]:
            raise ValueError(
                f'state batch size {state.batch_size} does not match input '
                f'batch size {x.shape[0]}'
            )
        out, new_history, new_tail = self._forward_chunk_stream(
            x, state.history, state.tail,
        )
        state.history = None if new_history is None else new_history.detach()
        state.tail = None if new_tail is None else new_tail.detach()
        state.total += x.shape[-1]
        return out
