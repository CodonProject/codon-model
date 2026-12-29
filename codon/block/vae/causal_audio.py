"""Parameterizable causal audio VAE encoder and decoder blocks.

The encoder is a causal convolution stem followed by sliding-window causal
Transformer blocks and a linear latent projection; the decoder is a latent
projection followed by causal transposed-convolution upsampling blocks and
causal residual blocks. Every structural dimension, width, kernel, stride,
normalization epsilon, activation, dropout and attention option is a
constructor argument. Streaming chunk inference is supported through the
state dataclasses in this module.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence
import torch
import torch.nn as nn
from codon.base import BasicModel

from typing import Union

from codon.block.activation import SiLU, get_activation
from codon.ops.audio import try_channel_norm
from codon.block.conv import CausalConv, CausalConvState
from codon.block.norm import LayerNorm
from codon.block.vae.blocks import CausalUpsampleBlock, CausalUpsampleState
from codon.block.vae.transformer import CausalTransformerBlock
from codon.model.cache import KVLayerCache


@dataclass
class CausalAudioEncoderState:
    '''Streaming state for :class:`CausalAudioVAEEncoder`.

    Attributes:
        stem (List[CausalConvState]): One convolution state per stem stage.
        attention (List[KVLayerCache]): One causal KV cache per Transformer block.
    '''
    stem: List[CausalConvState] = field(default_factory=list)
    attention: List[KVLayerCache] = field(default_factory=list)

    def reset(self) -> 'CausalAudioEncoderState':
        '''Resets all stem states and attention caches.'''
        for state in self.stem:
            state.reset()
        for cache in self.attention:
            cache.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> 'CausalAudioEncoderState':
        '''Moves all nested states to a device / dtype.'''
        for state in self.stem:
            state.to(device=device, dtype=dtype)
        for cache in self.attention:
            cache.to(device=device, dtype=dtype)
        return self


@dataclass
class CausalAudioDecoderState:
    '''Streaming state for :class:`CausalAudioVAEDecoder`.

    Attributes:
        upsample (List[CausalUpsampleState]): State of each upsampling block.
        final (CausalConvState, optional): State of the final convolution.
    '''
    upsample: List[CausalUpsampleState] = field(default_factory=list)
    final: Optional[CausalConvState] = None

    def reset(self) -> 'CausalAudioDecoderState':
        '''Resets all upsampling and final-convolution states.'''
        for state in self.upsample:
            state.reset()
        if self.final is not None:
            self.final.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> 'CausalAudioDecoderState':
        '''Moves all nested states to a device / dtype.'''
        for state in self.upsample:
            state.to(device=device, dtype=dtype)
        if self.final is not None:
            self.final.to(device=device, dtype=dtype)
        return self


@dataclass
class CausalAudioVAEState:
    '''Streaming state for the full :class:`CausalAudioVAE`.'''
    encoder: CausalAudioEncoderState
    decoder: CausalAudioDecoderState

    def reset(self) -> 'CausalAudioVAEState':
        '''Resets encoder and decoder states.'''
        self.encoder.reset()
        self.decoder.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> 'CausalAudioVAEState':
        '''Moves encoder and decoder states to a device / dtype.'''
        self.encoder.to(device=device, dtype=dtype)
        self.decoder.to(device=device, dtype=dtype)
        return self


class _StemBlock(BasicModel):
    '''Causal convolution + channel LayerNorm + activation + dropout.'''

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        weight_norm: bool = False,
        activation: Optional[str] = 'silu',
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv = CausalConv(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            norm=None,
            activation=None,
            use_res=False,
            dropout=0.0,
            bias=bias,
            weight_norm=weight_norm,
        )
        self.norm = LayerNorm(out_channels, eps=norm_eps, channel_first=True)
        self.act = None if activation is None else get_activation(activation)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConvState] = None,
    ) -> torch.Tensor:
        y = self.conv(x, state=state)
        if type(self.act) is SiLU:
            fused = try_channel_norm(y, self.norm)
            if fused is not None:
                return self.dropout(fused)
        y = self.norm(y)
        if self.act is not None:
            y = self.act(y)
        return self.dropout(y)


class CausalAudioVAEEncoder(BasicModel):
    '''Parameterizable causal convolution stem + windowed Transformer encoder.

    Args:
        input_channels (int, optional): Number of input waveform channels. Defaults to 1.
        stem_channels (Sequence[int], optional): Hidden channels of the intermediate stem stages. Defaults to (32, 96, 192).
        model_dim (int, optional): Transformer hidden dimension. Defaults to 320.
        num_layers (int, optional): Number of Transformer blocks. Defaults to 14.
        num_heads (int, optional): Number of attention heads. Defaults to 5.
        swiglu_hidden (int, optional): SwiGLU hidden width. Defaults to 1312.
        latent_dim (int, optional): Output latent channel count. Defaults to 96.
        kernel_size (int, optional): Stem convolution kernel size. Defaults to 7.
        strides (Sequence[int], optional): One stride per stem stage, length ``len(stem_channels) + 1``. Defaults to (4, 4, 4, 5).
        window_size (int, optional): Attended tokens including the query itself (None = full causal attention). Defaults to 64.
        activation (str, optional): Activation name, or None. Defaults to 'silu'.
        norm_eps (float, optional): LayerNorm epsilon. Defaults to 1e-6.
        dropout (float, optional): Residual/stem dropout. Defaults to 0.0.
        attn_dropout (float, optional): Attention dropout. Defaults to 0.0.
        mlp_ratio (float, optional): Fallback SwiGLU width ratio when ``swiglu_hidden`` is None. Defaults to 4.0.
        num_kv_heads (int, optional): KV heads for GQA (None = same as heads).
        qk_norm (bool, optional): Apply QK RMSNorm. Defaults to False.
        use_gate (bool, optional): Apply output gate in attention. Defaults to False.
        attention_bias (bool, optional): Bias in attention projections. Defaults to False.
        mlp_bias (bool, optional): Bias in SwiGLU projections. Defaults to False.
        rope_dim (int, optional): Rotary embedding dimensions. Defaults to 0.
        use_triton (bool, optional): Use Triton attention fast paths. Defaults to False.
        native_gqa (bool, optional): Use native grouped-query attention. Defaults to False.
        fuse_qkv (bool, optional): Fuse QKV projections. Defaults to False.
        chunk_size (int, optional): Chunk-wise causal attention chunk size.
        chunk_window_size (int, optional): Chunk-wise causal window.
        sink_chunks (int, optional): Number of initial sink chunks. Defaults to 0.
        stem_dilation (int, optional): Dilation of stem convolutions. Defaults to 1.
        stem_groups (int, optional): Groups of stem convolutions. Defaults to 1.
        stem_bias (bool, optional): Bias of stem convolutions. Defaults to True.
        stem_weight_norm (bool, optional): Weight norm of stem convolutions. Defaults to False.
        latent_bias (bool, optional): Bias of the latent projection. Defaults to True.
    '''

    def __init__(
        self,
        input_channels: int = 1,
        stem_channels: Sequence[int] = (32, 96, 192),
        model_dim: int = 320,
        num_layers: int = 14,
        num_heads: int = 5,
        swiglu_hidden: Optional[int] = 1312,
        latent_dim: int = 96,
        kernel_size: int = 7,
        strides: Sequence[int] = (4, 4, 4, 5),
        window_size: Optional[int] = 64,
        activation: Optional[str] = 'silu',
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        num_kv_heads: Optional[int] = None,
        qk_norm: bool = False,
        use_gate: bool = False,
        attention_bias: bool = False,
        mlp_bias: bool = False,
        rope_dim: int = 0,
        use_triton: bool = False,
        native_gqa: bool = False,
        fuse_qkv: bool = False,
        chunk_size: Optional[int] = None,
        chunk_window_size: Optional[int] = None,
        sink_chunks: int = 0,
        stem_dilation: int = 1,
        stem_groups: int = 1,
        stem_bias: bool = True,
        stem_weight_norm: bool = False,
        latent_bias: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(stem_channels, (list, tuple)):
            stem_channels = tuple(stem_channels)
        if not isinstance(strides, (list, tuple)):
            strides = tuple(strides)
        if len(strides) != len(stem_channels) + 1:
            raise ValueError('len(strides) must equal len(stem_channels) + 1')
        if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers < 0:
            raise ValueError(f'num_layers must be a non-negative int, got {num_layers!r}')
        self.input_channels = input_channels
        self.stem_channels = tuple(stem_channels)
        self.model_dim = model_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.swiglu_hidden = swiglu_hidden
        self.latent_dim = latent_dim
        self.kernel_size = kernel_size
        self.strides = tuple(strides)
        self.window_size = window_size
        self.activation = activation
        self.norm_eps = norm_eps
        self.hop_length = 1
        for stride in self.strides:
            self.hop_length *= int(stride)

        stem_layers = []
        in_channels = input_channels
        for out_channels, stride in zip((*self.stem_channels, model_dim), self.strides):
            stem_layers.append(
                _StemBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride,
                    dilation=stem_dilation,
                    groups=stem_groups,
                    bias=stem_bias,
                    weight_norm=stem_weight_norm,
                    activation=activation,
                    norm_eps=norm_eps,
                    dropout=dropout,
                )
            )
            in_channels = out_channels
        self.stem = nn.ModuleList(stem_layers)
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(
                model_dim,
                num_heads,
                swiglu_hidden,
                window_size,
                mlp_ratio=mlp_ratio,
                num_kv_heads=num_kv_heads,
                qk_norm=qk_norm,
                use_gate=use_gate,
                attention_bias=attention_bias,
                mlp_bias=mlp_bias,
                dropout=dropout,
                attn_dropout=attn_dropout,
                mlp_dropout=dropout,
                norm_eps=norm_eps,
                rope_dim=rope_dim,
                use_triton=use_triton,
                native_gqa=native_gqa,
                fuse_qkv=fuse_qkv,
                chunk_size=chunk_size,
                chunk_window_size=chunk_window_size,
                sink_chunks=sink_chunks,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = LayerNorm(model_dim, eps=norm_eps)
        self.latent_proj = nn.Linear(model_dim, latent_dim, bias=latent_bias)
        self.latent_norm = LayerNorm(latent_dim, eps=norm_eps)

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalAudioEncoderState:
        '''Allocates a streaming state for a new sequence.'''
        if device is None or dtype is None:
            parameter = next(self.parameters())
            if device is None:
                device = parameter.device
            if dtype is None:
                dtype = parameter.dtype
        return CausalAudioEncoderState(
            stem=[
                layer.conv.init_state(batch_size, device=device, dtype=dtype)
                for layer in self.stem
            ],
            attention=[KVLayerCache() for _ in self.blocks],
        )

    def forward(
        self,
        audio: torch.Tensor,
        state: Optional[CausalAudioEncoderState] = None,
    ) -> torch.Tensor:
        '''Encode waveform ``[B, input_channels, T]`` to latent ``[B, latent_dim, T_latent]``.'''
        if audio.ndim != 3 or audio.shape[1] != self.input_channels:
            raise ValueError(
                f'expected audio [B, {self.input_channels}, T], got {tuple(audio.shape)}'
            )
        if state is not None:
            if not isinstance(state, CausalAudioEncoderState):
                raise TypeError(
                    f'state must be CausalAudioEncoderState, got {type(state).__name__}'
                )
            if len(state.stem) != len(self.stem) or len(state.attention) != len(self.blocks):
                raise ValueError('encoder stream state does not match this encoder')
        if audio.shape[-1] == 0:
            return audio.new_empty((audio.shape[0], self.latent_dim, 0))
        x = audio
        for index, layer in enumerate(self.stem):
            x = layer(x, state=None if state is None else state.stem[index])
        x = x.transpose(1, 2)
        for index, block in enumerate(self.blocks):
            x = block(
                x,
                past_key_value=None if state is None else state.attention[index],
            )
        x = self.final_norm(x)
        x = self.latent_proj(x)
        x = self.latent_norm(x)
        return x.transpose(1, 2).contiguous()


class CausalAudioVAEDecoder(BasicModel):
    '''Parameterizable latent decoder with causal upsampling blocks.

    Args:
        latent_dim (int, optional): Input latent channels. Defaults to 96.
        model_dim (int, optional): Hidden channels after latent projection. Defaults to 704.
        up_channels (Sequence[int], optional): Output channels of each upsampling stage. Defaults to (704, 576, 480, 320).
        num_res_blocks (int or Sequence[int], optional): Residual blocks per stage. Defaults to (2, 2, 1, 2).
        strides (Sequence[int], optional): Upsampling stride per stage. Defaults to (5, 4, 4, 4).
        kernel_size (int, optional): Residual convolution kernel size. Defaults to 3.
        final_kernel_size (int, optional): Final output convolution kernel size. Defaults to 7.
        output_channels (int, optional): Number of output waveform channels. Defaults to 1.
        final_bias (bool, optional): Whether the final convolution has a bias. Defaults to False (exact 42M preset).
        upsample_kernel_size (int or Sequence[int], optional): Transposed convolution kernel size; defaults to 2 * stride.
        upsample_dilation (int or Sequence[int], optional): Dilation of transposed convolutions. Defaults to 1.
        upsample_groups (int, optional): Groups of transposed convolutions. Defaults to 1.
        upsample_bias (bool, optional): Bias of transposed convolutions. Defaults to True.
        upsample_weight_norm (bool, optional): Weight norm of transposed convolutions. Defaults to False.
        activation (str, optional): Activation name, or None. Defaults to 'silu'.
        norm_eps (float, optional): LayerNorm epsilon. Defaults to 1e-6.
        dropout (float, optional): Dropout probability. Defaults to 0.0.
        res_dilation (int, optional): Dilation of residual convolutions. Defaults to 1.
        res_groups (int, optional): Groups of residual convolutions. Defaults to 1.
        res_bias (bool, optional): Bias of residual convolutions. Defaults to True.
        res_weight_norm (bool, optional): Weight norm of residual convolutions. Defaults to False.
        residual_scale (float, optional): Residual branch scale. Defaults to 1.0.
        latent_bias (bool, optional): Bias of the latent projection. Defaults to True.
        final_weight_norm (bool, optional): Weight norm of the final convolution. Defaults to False.
    '''

    def __init__(
        self,
        latent_dim: int = 96,
        model_dim: int = 704,
        up_channels: Sequence[int] = (704, 576, 480, 320),
        num_res_blocks: Union[int, Sequence[int]] = (2, 2, 1, 2),
        strides: Sequence[int] = (5, 4, 4, 4),
        kernel_size: int = 3,
        final_kernel_size: int = 7,
        output_channels: int = 1,
        final_bias: bool = False,
        upsample_kernel_size: Optional[Union[int, Sequence[int]]] = None,
        upsample_dilation: Union[int, Sequence[int]] = 1,
        upsample_groups: int = 1,
        upsample_bias: bool = True,
        upsample_weight_norm: bool = False,
        activation: Optional[str] = 'silu',
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
        res_dilation: Union[int, Sequence[int]] = 1,
        res_groups: int = 1,
        res_bias: bool = True,
        res_weight_norm: bool = False,
        residual_scale: float = 1.0,
        latent_bias: bool = True,
        final_weight_norm: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(up_channels, (list, tuple)):
            up_channels = tuple(up_channels)
        if not isinstance(strides, (list, tuple)):
            strides = tuple(strides)
        if isinstance(num_res_blocks, int) and not isinstance(num_res_blocks, bool):
            num_res_blocks = (num_res_blocks,) * len(up_channels)
        elif isinstance(num_res_blocks, (list, tuple)):
            num_res_blocks = tuple(num_res_blocks)
        else:
            raise TypeError('num_res_blocks must be an int or a sequence of ints')
        if not (len(up_channels) == len(strides) == len(num_res_blocks)):
            raise ValueError('up_channels, num_res_blocks and strides must align')
        self.latent_dim = latent_dim
        self.model_dim = model_dim
        self.up_channels = tuple(up_channels)
        self.num_res_blocks = tuple(num_res_blocks)
        self.strides = tuple(strides)
        self.output_channels = output_channels
        self.hop_length = 1
        for stride in self.strides:
            self.hop_length *= int(stride)
        self.latent_proj = nn.Linear(latent_dim, model_dim, bias=latent_bias)
        self.latent_norm = LayerNorm(model_dim, eps=norm_eps)

        blocks = []
        in_channels = model_dim
        for out_channels, stride, res_blocks in zip(self.up_channels, self.strides, self.num_res_blocks):
            blocks.append(
                CausalUpsampleBlock(
                    in_channels,
                    out_channels,
                    stride,
                    res_blocks,
                    kernel_size=kernel_size,
                    dilation=res_dilation,
                    groups=res_groups,
                    bias=res_bias,
                    weight_norm=res_weight_norm,
                    dropout=dropout,
                    activation=activation,
                    norm_eps=norm_eps,
                    upsample_kernel_size=upsample_kernel_size,
                    upsample_dilation=upsample_dilation,
                    upsample_groups=upsample_groups,
                    upsample_bias=upsample_bias,
                    upsample_weight_norm=upsample_weight_norm,
                    residual_scale=residual_scale,
                )
            )
            in_channels = out_channels
        self.up_blocks = nn.ModuleList(blocks)
        self.final_conv = CausalConv(
            in_channels,
            output_channels,
            kernel_size=final_kernel_size,
            stride=1,
            dilation=1,
            norm=None,
            activation=None,
            use_res=False,
            dropout=0.0,
            bias=final_bias,
            weight_norm=final_weight_norm,
        )

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalAudioDecoderState:
        '''Allocates a streaming state for a new sequence.'''
        if device is None or dtype is None:
            parameter = next(self.parameters())
            if device is None:
                device = parameter.device
            if dtype is None:
                dtype = parameter.dtype
        return CausalAudioDecoderState(
            upsample=[
                block.init_state(batch_size, device=device, dtype=dtype)
                for block in self.up_blocks
            ],
            final=self.final_conv.init_state(batch_size, device=device, dtype=dtype),
        )

    def forward(
        self,
        latent: torch.Tensor,
        state: Optional[CausalAudioDecoderState] = None,
    ) -> torch.Tensor:
        '''Decode latent ``[B, latent_dim, T_latent]`` to waveform ``[B, output_channels, T_latent * hop_length]``.'''
        if latent.ndim != 3 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f'expected latent [B, {self.latent_dim}, T], got {tuple(latent.shape)}'
            )
        if state is not None:
            if not isinstance(state, CausalAudioDecoderState):
                raise TypeError(
                    f'state must be CausalAudioDecoderState, got {type(state).__name__}'
                )
            if len(state.upsample) != len(self.up_blocks) or state.final is None:
                raise ValueError('decoder stream state does not match this decoder')
        if latent.shape[-1] == 0:
            return latent.new_empty((latent.shape[0], self.output_channels, 0))
        x = self.latent_proj(latent.transpose(1, 2))
        x = self.latent_norm(x).transpose(1, 2)
        for index, block in enumerate(self.up_blocks):
            x = block(x, state=None if state is None else state.upsample[index])
        return self.final_conv(x, state=None if state is None else state.final)
