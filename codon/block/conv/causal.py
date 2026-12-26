from codon import *
from .block import ConvBlock


@dataclass
class CausalConv1dState:
    '''Streaming state for :class:`CausalConv1d`.

    Attributes:
        history (torch.Tensor, optional): Last ``padding`` input samples with
            shape ``[Batch, in_channels, padding]``. ``None`` means the state
            has not been initialized yet.
        total (int): Number of input time steps consumed by the stream so far.
    '''
    history: Optional[torch.Tensor] = None
    total: int = 0

    def reset(self) -> 'CausalConv1dState':
        '''Resets the state to the beginning of a sequence.'''
        if self.history is not None:
            self.history.zero_()
        self.total = 0
        return self

    def to(self, device: Optional[torch.device] = None,
           dtype: Optional[torch.dtype] = None) -> 'CausalConv1dState':
        '''Moves the cached history to a device / dtype.'''
        if self.history is not None:
            self.history = self.history.to(device=device, dtype=dtype)
        return self


@dataclass
class CausalConvTranspose1dState:
    '''Streaming state for :class:`CausalConvTranspose1d`.

    Attributes:
        history (torch.Tensor, optional): Previous input frames required for
            the overlap of the transposed convolution, with shape
            ``[Batch, in_channels, history_frames]``. ``None`` means the state
            has not been initialized yet.
    '''
    history: Optional[torch.Tensor] = None

    def reset(self) -> 'CausalConvTranspose1dState':
        '''Resets the state to the beginning of a sequence.'''
        if self.history is not None:
            self.history.zero_()
        return self

    def to(self, device: Optional[torch.device] = None,
           dtype: Optional[torch.dtype] = None) -> 'CausalConvTranspose1dState':
        '''Moves the cached history to a device / dtype.'''
        if self.history is not None:
            self.history = self.history.to(device=device, dtype=dtype)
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


class CausalConv1d(BasicModel):
    '''
    Causal 1D Convolution layer.
    
    Implemented via Dilated Convolution and Causal Padding, ensuring the output 
    at the current time step depends only on current and past inputs, not the future.
    Commonly used for time-series data processing and waveform generation (e.g., WaveNet).

    Attributes:
        block (ConvBlock): The main convolution block.
        downsample (ConvBlock, optional): The downsampling layer for residual connection.
        padding (int): The amount of padding applied.
        use_res (bool): Whether to use residual connection.
    '''

    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 3, 
        dilation: int = 1, 
        norm: str = None,
        activation: str = 'leaky_relu',
        leaky_relu: float = 0.1, 
        use_res: bool = True, 
        dropout: float = 0.2,
        stride: int = 1,
        bias: bool = True,
        weight_norm: bool = True,
    ):
        '''
        Initializes the CausalConv1d module.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size (int, optional): Kernel size. Defaults to 3.
            dilation (int, optional): Dilation factor. Defaults to 1.
            norm (str, optional): Normalization type. Defaults to None.
            activation (str, optional): Activation function type. Defaults to 'leaky_relu'.
            leaky_relu (float, optional): Negative slope for LeakyReLU (only valid when activation='leaky_relu'). Defaults to 0.1.
            use_res (bool, optional): Whether to use residual connection. Defaults to True.
            dropout (float, optional): Dropout probability. Defaults to 0.2.
            stride (int, optional): Convolution stride. Streaming output frames are
                aligned to global frame indices ``j = 0, 1, ...`` where frame ``j``
                ends at input position ``j * stride``. Defaults to 1.
            bias (bool, optional): Whether the convolution has a bias term. Defaults to True.
            weight_norm (bool, optional): Whether to apply weight normalization to the
                convolution. Defaults to True (existing behavior).
        '''
        super().__init__()

        if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
            raise ValueError(f'stride must be a positive int, got {stride!r}')
        if not isinstance(kernel_size, int) or isinstance(kernel_size, bool) or kernel_size <= 0:
            raise ValueError(f'kernel_size must be a positive int, got {kernel_size!r}')
        if not isinstance(dilation, int) or isinstance(dilation, bool) or dilation <= 0:
            raise ValueError(f'dilation must be a positive int, got {dilation!r}')
        if use_res and stride != 1:
            raise ValueError('use_res=True requires stride=1 (residual and output lengths must match)')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.stride = stride
        self.weight_norm = bool(weight_norm)
        self.padding = (kernel_size - 1) * dilation
        self.use_res = use_res
        
        self.block = ConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            dim=1,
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
                dim=1,
                norm=None,
                activation=None,
                dropout=0.0
            )

    def _forward_chunk(
        self,
        x: torch.Tensor,
        history: Optional[torch.Tensor],
        total: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], int]:
        '''Runs one chunk with causal-conv alignment across arbitrary strides.

        For a stride ``s``, full-sequence output frame ``j`` ends at input
        position ``j * s``. Concatenating the cached ``padding`` samples with
        the new chunk and slicing at ``delta = (-total) % s`` aligns every
        produced output frame to the global stride grid, so arbitrary chunk
        boundaries never change the result.
        '''
        batch, channels, length = x.shape
        if channels != self.in_channels:
            raise ValueError(
                f'expected {self.in_channels} input channels, got {channels}'
            )
        padding = self.padding
        if padding > 0:
            if history is None:
                history = x.new_zeros((batch, channels, padding))
            elif history.shape != (batch, channels, padding):
                raise ValueError(
                    f'state history shape must be {(batch, channels, padding)}, '
                    f'got {tuple(history.shape)}'
                )
            elif history.device != x.device or history.dtype != x.dtype:
                history = history.to(device=x.device, dtype=x.dtype)
            full = torch.cat((history, x), dim=-1)
        else:
            full = x

        old_frames = (total + self.stride - 1) // self.stride
        new_frames = (total + length + self.stride - 1) // self.stride
        if new_frames > old_frames:
            delta = (-total) % self.stride
            segment = full[..., delta:] if delta else full
            out = self.block(segment)
            expected = new_frames - old_frames
            if out.shape[-1] != expected:
                raise RuntimeError(
                    f'internal causal chunk mismatch: expected {expected} frames, '
                    f'got {out.shape[-1]}'
                )
        else:
            out = x.new_empty((batch, self.out_channels, 0))

        if self.use_res:
            residual = x
            if self.downsample is not None:
                residual = self.downsample(residual)
            out = out + residual

        if padding > 0:
            new_history = full[..., -padding:]
        else:
            new_history = None
        return out, new_history, total + length

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalConv1dState:
        '''Allocates a zero-initialized streaming state for a new sequence.'''
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError(f'batch_size must be a positive int, got {batch_size!r}')
        weight = self.block.conv.weight
        if device is None:
            device = weight.device
        if dtype is None:
            dtype = weight.dtype
        history = torch.zeros(
            batch_size, self.in_channels, self.padding, device=device, dtype=dtype
        )
        return CausalConv1dState(history=history, total=0)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConv1dState] = None,
    ) -> torch.Tensor:
        '''
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor. Shape: [Batch, in_channels, Seq_Len]
            state (CausalConv1dState, optional): Streaming state. When given, the
                input is treated as the next chunk of the same sequence and the
                state is updated in place. When omitted, this is a stateless
                (full-sequence) forward call.

        Returns:
            torch.Tensor: Output tensor. Shape: [Batch, out_channels, ceil(Seq_Len / stride)]
        '''
        if x.ndim != 3:
            raise ValueError(f'expected 3D input [Batch, Channels, Time], got {tuple(x.shape)}')
        if state is None:
            if x.shape[-1] == 0:
                return x.new_empty((x.shape[0], self.out_channels, 0))
            out, _, _ = self._forward_chunk(x, None, 0)
            return out
        if not isinstance(state, CausalConv1dState):
            raise TypeError(
                f'state must be CausalConv1dState, got {type(state).__name__}'
            )
        if state.total < 0:
            raise ValueError(f'state.total must be non-negative, got {state.total}')
        out, new_history, new_total = self._forward_chunk(
            x, state.history, state.total
        )
        if state.history is not None or self.padding > 0:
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
        dropout: float = 0.2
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

        Returns:
            nn.Sequential: A sequential model containing multiple CausalConv1d layers.
        '''
        layers, _ = calculate_causal_layer(step, kernel_size)
        model = []
        for i in range(layers):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else out_channels

            model.append(CausalConv1d(
                in_channels=in_ch, 
                out_channels=out_channels, 
                kernel_size=kernel_size, 
                dilation=dilation, 
                norm=norm,
                activation=activation,
                leaky_relu=leaky_relu, 
                use_res=use_res, 
                dropout=dropout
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
        dropout: float = 0.2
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

        Returns:
            nn.Sequential: A sequential model containing multiple CausalConv1d layers.
        '''
        layers = []
        for i in range(len(num_channels)):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]

            layers.append(CausalConv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                dilation=dilation,
                norm=norm,
                activation=activation,
                leaky_relu=leaky_relu,
                use_res=use_res,
                dropout=dropout
            ))

        return nn.Sequential(*layers)


class CausalConvTranspose1d(BasicModel):
    '''Causal 1D transposed convolution with optional streaming state.

    The layer is the causal counterpart of a strided causal convolution: each
    input frame at global index ``i`` expands to output positions starting at
    ``i * stride``, and the trailing tail beyond ``input_frames * stride`` is
    cropped. This matches the causal upsamplers used by waveform decoders
    (for example an upsample factor ``stride`` with kernel size ``2 * stride``).

    Streaming uses :class:`CausalConvTranspose1dState` to keep the last
    ``history_frames = floor(dilation * (kernel_size - 1) / stride)`` input
    frames, which contain all overlap needed by the following chunk. For any
    chunking of the input frames, the concatenated streaming outputs are
    identical to a single full-sequence call (in eval mode with deterministic
    layers).

    Attributes:
        conv (nn.ConvTranspose1d): Underlying transposed convolution (weight
            normalization is applied via parametrizations when enabled).
        stride (int): Output stride.
        kernel_size (int): Kernel size.
        dilation (int): Dilation factor.
        history_frames (int): Number of past input frames kept in the state.
    '''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        kernel_size: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        weight_norm: bool = False,
    ):
        '''
        Initializes the CausalConvTranspose1d module.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            stride (int): Upsampling stride.
            kernel_size (int, optional): Kernel size. Defaults to ``2 * stride``.
            dilation (int, optional): Dilation factor. Defaults to 1.
            groups (int, optional): Number of grouped channels. Defaults to 1.
            bias (bool, optional): Whether the transposed convolution has a bias
                term. Defaults to True.
            weight_norm (bool, optional): Whether to apply weight normalization
                via parametrizations. Defaults to False.
        '''
        super().__init__()

        if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
            raise ValueError(f'stride must be a positive int, got {stride!r}')
        if kernel_size is None:
            kernel_size = 2 * stride
        if not isinstance(kernel_size, int) or isinstance(kernel_size, bool) or kernel_size <= 0:
            raise ValueError(f'kernel_size must be a positive int, got {kernel_size!r}')
        if not isinstance(dilation, int) or isinstance(dilation, bool) or dilation <= 0:
            raise ValueError(f'dilation must be a positive int, got {dilation!r}')
        if not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0:
            raise ValueError(f'groups must be a positive int, got {groups!r}')
        if dilation * (kernel_size - 1) + 1 < stride:
            raise ValueError(
                'dilation * (kernel_size - 1) + 1 must be >= stride so that '
                'each input frame covers its full output stride '
                f'(got dilation={dilation}, kernel_size={kernel_size}, stride={stride})'
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.groups = groups
        self.weight_norm = bool(weight_norm)
        self.history_frames = ((kernel_size - 1) * dilation) // stride

        self.conv = nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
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
    ) -> CausalConvTranspose1dState:
        '''Allocates a zero-initialized streaming state for a new sequence.'''
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError(f'batch_size must be a positive int, got {batch_size!r}')
        weight = self.conv.weight
        if device is None:
            device = weight.device
        if dtype is None:
            dtype = weight.dtype
        history = torch.zeros(
            batch_size, self.in_channels, self.history_frames,
            device=device, dtype=dtype,
        )
        return CausalConvTranspose1dState(history=history)

    def _forward_chunk(
        self,
        x: torch.Tensor,
        history: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch, channels, length = x.shape
        if channels != self.in_channels:
            raise ValueError(
                f'expected {self.in_channels} input channels, got {channels}'
            )
        if length == 0:
            if history is not None:
                new_history = history
            else:
                new_history = x.new_zeros(
                    (batch, channels, self.history_frames)
                )
            return x.new_empty((batch, self.out_channels, 0)), new_history

        frames = self.history_frames
        if frames > 0:
            if history is None:
                history = x.new_zeros((batch, channels, frames))
            elif history.shape != (batch, channels, frames):
                raise ValueError(
                    f'state history shape must be {(batch, channels, frames)}, '
                    f'got {tuple(history.shape)}'
                )
            elif history.device != x.device or history.dtype != x.dtype:
                history = history.to(device=x.device, dtype=x.dtype)
            buffer = torch.cat((history, x), dim=-1)
            full_out = self.conv(buffer)
            start = frames * self.stride
            end = start + length * self.stride
            out = full_out[..., start:end]
            new_history = buffer[..., -frames:].detach()
        else:
            if history is not None and history.numel() > 0:
                raise ValueError(
                    f'expected empty state history for history_frames=0, '
                    f'got {tuple(history.shape)}'
                )
            out = self.conv(x)[..., :length * self.stride]
            new_history = None

        expected = length * self.stride
        if out.shape[-1] != expected:
            raise RuntimeError(
                f'internal causal transpose chunk mismatch: expected {expected} '
                f'output samples, got {out.shape[-1]}'
            )
        return out, new_history

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConvTranspose1dState] = None,
    ) -> torch.Tensor:
        '''
        Forward pass.

        Args:
            x (torch.Tensor): Input frames ``[Batch, in_channels, Frames]``.
            state (CausalConvTranspose1dState, optional): Streaming state. When
                given, ``x`` is the next chunk of the same sequence and the
                state is updated in place with the last ``history_frames``
                input frames. When omitted, this is a stateless full-sequence
                call.

        Returns:
            torch.Tensor: Output ``[Batch, out_channels, Frames * stride]``.
        '''
        if x.ndim != 3:
            raise ValueError(
                f'expected 3D input [Batch, Channels, Time], got {tuple(x.shape)}'
            )
        if state is None:
            out, _ = self._forward_chunk(x, None)
            return out
        if not isinstance(state, CausalConvTranspose1dState):
            raise TypeError(
                f'state must be CausalConvTranspose1dState, '
                f'got {type(state).__name__}'
            )
        out, new_history = self._forward_chunk(x, state.history)
        state.history = None if new_history is None else new_history.detach()
        return out
