"""Exact-budget causal audio VAE prototype for parameter-count research.

This is a research prototype (not wired into the training pipelines) built
from ``codon`` building blocks: ``ConvBlock`` for 1D convolutions,
``LayerNorm``, ``MultiHeadAttention`` for causal/windowed self-attention,
``MLP.SwiGLU`` for the gated feed-forward network and ``BasicModel`` as the
module base class.  The default configuration has exactly 24,000,000
learnable parameters in the encoder and 18,000,000 in the decoder
(42,000,000 total), as verified by ``python research/verify_params.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from codon import BasicModel
from codon.block.activation import get_activation
from codon.block.attention.mha import MultiHeadAttention
from codon.block.conv import (
    CausalConv,
    CausalConvState,
    CausalConvTranspose,
    CausalConvTransposeState,
)
from codon.block.mlp import MLP
from codon.block.norm import LayerNorm
from codon.model.cache import KVLayerCache

try:  # support both ``import research.model`` and script execution
    from .params import DEFAULT_DECODER_CONFIG, DEFAULT_ENCODER_CONFIG
except ImportError:  # pragma: no cover
    from params import DEFAULT_DECODER_CONFIG, DEFAULT_ENCODER_CONFIG


class ChannelLayerNorm(BasicModel):
    """Channel-first adapter around :class:`codon.block.norm.LayerNorm`."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = LayerNorm(channels, eps=eps, channel_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


@dataclass
class CausalUpsampleState:
    """Streaming state for one :class:`CausalUpsampleBlock`."""

    up: CausalConvTransposeState
    res: List[CausalConvState] = field(default_factory=list)

    def reset(self) -> "CausalUpsampleState":
        self.up.reset()
        for state in self.res:
            state.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "CausalUpsampleState":
        self.up.to(device=device, dtype=dtype)
        for state in self.res:
            state.to(device=device, dtype=dtype)
        return self


@dataclass
class CausalAudioEncoderState:
    """Streaming state for :class:`CausalAudioVAEEncoder`.

    ``stem`` holds one convolution state per stem stage; ``attention`` holds
    one :class:`KVLayerCache` per transformer block (the library's causal
    sliding-window KV cache).
    """

    stem: List[CausalConvState] = field(default_factory=list)
    attention: List[KVLayerCache] = field(default_factory=list)

    def reset(self) -> "CausalAudioEncoderState":
        for state in self.stem:
            state.reset()
        for cache in self.attention:
            cache.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "CausalAudioEncoderState":
        for state in self.stem:
            state.to(device=device, dtype=dtype)
        for cache in self.attention:
            cache.to(device=device, dtype=dtype)
        return self


@dataclass
class CausalAudioDecoderState:
    """Streaming state for :class:`CausalAudioVAEDecoder`."""

    upsample: List[CausalUpsampleState] = field(default_factory=list)
    final: Optional[CausalConvState] = None

    def reset(self) -> "CausalAudioDecoderState":
        for state in self.upsample:
            state.reset()
        if self.final is not None:
            self.final.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "CausalAudioDecoderState":
        for state in self.upsample:
            state.to(device=device, dtype=dtype)
        if self.final is not None:
            self.final.to(device=device, dtype=dtype)
        return self


@dataclass
class CausalAudioVAEState:
    """Streaming state for the full :class:`CausalAudioVAE`."""

    encoder: CausalAudioEncoderState
    decoder: CausalAudioDecoderState

    def reset(self) -> "CausalAudioVAEState":
        self.encoder.reset()
        self.decoder.reset()
        return self

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "CausalAudioVAEState":
        self.encoder.to(device=device, dtype=dtype)
        self.decoder.to(device=device, dtype=dtype)
        return self


class _StemBlock(BasicModel):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
    ) -> None:
        super().__init__()
        self.conv = CausalConv(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=1,
            norm=None,
            activation=None,
            leaky_relu=0.1,
            use_res=False,
            dropout=0.0,
            bias=True,
            weight_norm=False,
        )
        self.norm = ChannelLayerNorm(out_channels)
        self.act = get_activation('silu')

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConvState] = None,
    ) -> torch.Tensor:
        return self.act(self.norm(self.conv(x, state=state)))


class CausalSelfAttention(BasicModel):
    """Bias-free causal MHA backed by :class:`MultiHeadAttention`.

    ``window_size`` keeps the research-prototype convention: it is the
    number of attended tokens including the query itself.
    ``MultiHeadAttention`` counts the maximum index distance instead, so the
    value passed to it is ``window_size - 1``.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if window_size is not None and window_size < 1:
            raise ValueError("window_size must be positive or None")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.attn = MultiHeadAttention(
            hidden_size=model_dim,
            num_heads=num_heads,
            use_qk_norm=False,
            use_gate=False,
            dropout=0.0,
            bias=False,
            is_causal=True,
            window_size=(
                None if window_size is None else int(window_size) - 1
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[KVLayerCache] = None,
    ) -> torch.Tensor:
        return self.attn(x, past_key_value=past_key_value).output


class SwiGLUFFN(BasicModel):
    """Bias-free gated FFN backed by :meth:`MLP.SwiGLU`."""

    def __init__(self, model_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.mlp = MLP.SwiGLU(
            in_features=model_dim,
            hidden_features=hidden_dim,
            out_features=model_dim,
            bias=False,
            dropout=0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class CausalTransformerBlock(BasicModel):
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        swiglu_hidden: int,
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(model_dim)
        self.attn = CausalSelfAttention(model_dim, num_heads, window_size)
        self.norm2 = LayerNorm(model_dim)
        self.ffn = SwiGLUFFN(model_dim, swiglu_hidden)

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[KVLayerCache] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), past_key_value=past_key_value)
        x = x + self.ffn(self.norm2(x))
        return x


class CausalAudioVAEEncoder(BasicModel):
    """Causal conv stem -> windowed Transformer -> 96-d continuous latent."""

    def __init__(
        self,
        input_channels: int = 1,
        stem_channels: Sequence[int] = (32, 96, 192),
        model_dim: int = 320,
        num_layers: int = 14,
        num_heads: int = 5,
        swiglu_hidden: int = 1312,
        latent_dim: int = 96,
        kernel_size: int = 7,
        strides: Sequence[int] = (4, 4, 4, 5),
        window_size: Optional[int] = 64,
    ) -> None:
        super().__init__()
        if len(strides) != len(stem_channels) + 1:
            raise ValueError("len(strides) must equal len(stem_channels) + 1")
        self.input_channels = input_channels
        self.model_dim = model_dim
        self.latent_dim = latent_dim
        self.hop_length = 1
        for stride in strides:
            self.hop_length *= int(stride)

        stem_layers = []
        in_channels = input_channels
        for out_channels, stride in zip((*stem_channels, model_dim), strides):
            stem_layers.append(
                _StemBlock(in_channels, out_channels, kernel_size, stride)
            )
            in_channels = out_channels
        self.stem = nn.ModuleList(stem_layers)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    model_dim, num_heads, swiglu_hidden, window_size
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = LayerNorm(model_dim)
        self.latent_proj = nn.Linear(model_dim, latent_dim, bias=True)
        self.latent_norm = LayerNorm(latent_dim)

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalAudioEncoderState:
        if device is None or dtype is None:
            parameter = next(self.parameters())
            if device is None:
                device = parameter.device
            if dtype is None:
                dtype = parameter.dtype
        return CausalAudioEncoderState(
            stem=[
                layer.conv.init_state(
                    batch_size, device=device, dtype=dtype
                )
                for layer in self.stem
            ],
            attention=[KVLayerCache() for _ in self.blocks],
        )

    def forward(
        self,
        audio: torch.Tensor,
        state: Optional[CausalAudioEncoderState] = None,
    ) -> torch.Tensor:
        if audio.ndim != 3 or audio.shape[1] != self.input_channels:
            raise ValueError(
                f"expected audio [B, {self.input_channels}, T], got {tuple(audio.shape)}"
            )
        if state is not None:
            if not isinstance(state, CausalAudioEncoderState):
                raise TypeError(
                    f"state must be CausalAudioEncoderState, got {type(state).__name__}"
                )
            if len(state.stem) != len(self.stem) or len(state.attention) != len(self.blocks):
                raise ValueError("encoder stream state does not match this encoder")
        if audio.shape[-1] == 0:
            return audio.new_empty(
                (audio.shape[0], self.latent_dim, 0)
            )
        x = audio
        for index, layer in enumerate(self.stem):
            x = layer(
                x,
                state=None if state is None else state.stem[index],
            )
        x = x.transpose(1, 2)
        for index, block in enumerate(self.blocks):
            x = block(
                x,
                past_key_value=(
                    None if state is None else state.attention[index]
                ),
            )
        x = self.final_norm(x)
        x = self.latent_proj(x)
        x = self.latent_norm(x)
        return x.transpose(1, 2).contiguous()


class CausalResidualBlock(BasicModel):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = CausalConv(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            dilation=1,
            norm=None,
            activation=None,
            leaky_relu=0.1,
            use_res=False,
            dropout=0.0,
            bias=True,
            weight_norm=False,
        )
        self.norm = ChannelLayerNorm(channels)
        self.act = get_activation('silu')

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalConvState] = None,
    ) -> torch.Tensor:
        y = self.act(self.norm(self.conv(x, state=state)))
        return x + y


class CausalUpsampleBlock(BasicModel):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        num_res_blocks: int,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.up = CausalConvTranspose(
            in_channels,
            out_channels,
            stride=stride,
            kernel_size=2 * stride,
            dilation=1,
            groups=1,
            bias=True,
            weight_norm=False,
        )
        self.norm = ChannelLayerNorm(out_channels)
        self.act = get_activation('silu')
        self.res_blocks = nn.ModuleList(
            [
                CausalResidualBlock(out_channels, kernel_size)
                for _ in range(num_res_blocks)
            ]
        )

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalUpsampleState:
        if device is None or dtype is None:
            parameter = next(self.parameters())
            if device is None:
                device = parameter.device
            if dtype is None:
                dtype = parameter.dtype
        return CausalUpsampleState(
            up=self.up.init_state(batch_size, device=device, dtype=dtype),
            res=[
                block.conv.init_state(
                    batch_size, device=device, dtype=dtype
                )
                for block in self.res_blocks
            ],
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CausalUpsampleState] = None,
    ) -> torch.Tensor:
        if state is not None and not isinstance(state, CausalUpsampleState):
            raise TypeError(
                f"state must be CausalUpsampleState, got {type(state).__name__}"
            )
        x = self.up(x, state=None if state is None else state.up)
        x = self.act(self.norm(x))
        for index, block in enumerate(self.res_blocks):
            x = block(
                x,
                state=None if state is None else state.res[index],
            )
        return x


class CausalAudioVAEDecoder(BasicModel):
    """Continuous latent -> causal transposed-conv waveform decoder."""

    def __init__(
        self,
        latent_dim: int = 96,
        model_dim: int = 704,
        up_channels: Sequence[int] = (704, 576, 480, 320),
        num_res_blocks: Sequence[int] = (2, 2, 1, 2),
        strides: Sequence[int] = (5, 4, 4, 4),
        kernel_size: int = 3,
        final_kernel_size: int = 7,
        output_channels: int = 1,
        final_bias: bool = False,
    ) -> None:
        super().__init__()
        if not (len(up_channels) == len(strides) == len(num_res_blocks)):
            raise ValueError(
                "up_channels, num_res_blocks and strides must align"
            )
        if final_bias:
            raise ValueError(
                "final_bias=True breaks the exact 42M budget; "
                "see research/README.md"
            )
        self.latent_dim = latent_dim
        self.output_channels = output_channels
        self.hop_length = 1
        for stride in strides:
            self.hop_length *= int(stride)
        self.latent_proj = nn.Linear(latent_dim, model_dim, bias=True)
        self.latent_norm = LayerNorm(model_dim)

        blocks = []
        in_channels = model_dim
        for out_channels, stride, res_blocks in zip(
            up_channels, strides, num_res_blocks
        ):
            blocks.append(
                CausalUpsampleBlock(
                    in_channels,
                    out_channels,
                    stride,
                    res_blocks,
                    kernel_size,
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
            leaky_relu=0.1,
            use_res=False,
            dropout=0.0,
            bias=False,
            weight_norm=False,
        )

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalAudioDecoderState:
        if device is None or dtype is None:
            parameter = next(self.parameters())
            if device is None:
                device = parameter.device
            if dtype is None:
                dtype = parameter.dtype
        return CausalAudioDecoderState(
            upsample=[
                block.init_state(
                    batch_size, device=device, dtype=dtype
                )
                for block in self.up_blocks
            ],
            final=self.final_conv.init_state(
                batch_size, device=device, dtype=dtype
            ),
        )

    def forward(
        self,
        latent: torch.Tensor,
        state: Optional[CausalAudioDecoderState] = None,
    ) -> torch.Tensor:
        if latent.ndim != 3 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"expected latent [B, {self.latent_dim}, T], got {tuple(latent.shape)}"
            )
        if state is not None:
            if not isinstance(state, CausalAudioDecoderState):
                raise TypeError(
                    f"state must be CausalAudioDecoderState, got {type(state).__name__}"
                )
            if len(state.upsample) != len(self.up_blocks) or state.final is None:
                raise ValueError("decoder stream state does not match this decoder")
        if latent.shape[-1] == 0:
            return latent.new_empty(
                (latent.shape[0], self.output_channels, 0)
            )
        x = self.latent_proj(latent.transpose(1, 2))
        x = self.latent_norm(x).transpose(1, 2)
        for index, block in enumerate(self.up_blocks):
            x = block(
                x,
                state=None if state is None else state.upsample[index],
            )
        return self.final_conv(
            x, state=None if state is None else state.final
        )


class CausalAudioVAE(BasicModel):
    """Encoder + decoder wrapper with exactly 42M parameters by default."""

    def __init__(
        self,
        encoder_config: Optional[Dict[str, object]] = None,
        decoder_config: Optional[Dict[str, object]] = None,
    ) -> None:
        super().__init__()
        self.encoder = CausalAudioVAEEncoder(
            **{**(encoder_config or DEFAULT_ENCODER_CONFIG)}
        )
        self.decoder = CausalAudioVAEDecoder(
            **{**(decoder_config or DEFAULT_DECODER_CONFIG)}
        )
        if self.encoder.latent_dim != self.decoder.latent_dim:
            raise ValueError("encoder/decoder latent_dim mismatch")
        if self.encoder.hop_length != self.decoder.hop_length:
            raise ValueError("encoder/decoder hop_length mismatch")
        self.hop_length = self.encoder.hop_length
        self.latent_dim = self.encoder.latent_dim

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CausalAudioVAEState:
        return CausalAudioVAEState(
            encoder=self.encoder.init_state(
                batch_size, device=device, dtype=dtype
            ),
            decoder=self.decoder.init_state(
                batch_size, device=device, dtype=dtype
            ),
        )

    def encode(
        self,
        audio: torch.Tensor,
        state: Optional[CausalAudioEncoderState] = None,
    ) -> torch.Tensor:
        return self.encoder(audio, state=state)

    def decode(
        self,
        latent: torch.Tensor,
        target_length: Optional[int] = None,
        state: Optional[CausalAudioDecoderState] = None,
    ) -> torch.Tensor:
        waveform = self.decoder(latent, state=state)
        if target_length is not None:
            waveform = waveform[..., :target_length]
        return waveform

    def encode_chunk(
        self,
        audio: torch.Tensor,
        state: CausalAudioEncoderState,
    ) -> torch.Tensor:
        return self.encode(audio, state=state)

    def decode_chunk(
        self,
        latent: torch.Tensor,
        state: CausalAudioDecoderState,
    ) -> torch.Tensor:
        return self.decode(latent, state=state)

    def forward_chunk(
        self,
        audio: torch.Tensor,
        state: CausalAudioVAEState,
    ) -> torch.Tensor:
        if not isinstance(state, CausalAudioVAEState):
            raise TypeError(
                f"state must be CausalAudioVAEState, got {type(state).__name__}"
            )
        latent = self.encode_chunk(audio, state.encoder)
        return self.decode_chunk(latent, state.decoder)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(audio), target_length=audio.shape[-1])

    def parameter_counts(self) -> Dict[str, int]:
        return {
            "encoder": count_parameters(self.encoder),
            "decoder": count_parameters(self.decoder),
            "total": count_parameters(self),
        }


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
