from dataclasses import dataclass
from typing import Dict, List, Optional, Union
import torch
import torch.nn as nn
from codon.base import BasicModel
import math
from codon.block.codebook import VectorQuantize
from codon.block.conv import ConvBlock
from codon.model.types.autoencoder import AutoencoderOutput
from codon.model.types.audio import AudioAutoencoder


class Snake1d(BasicModel):
    '''
    Snake activation for 1D sequence tensors.

    Applies ``x + sin(alpha * x)^2 / (alpha + 1e-9)`` with a learnable per-channel
    frequency ``alpha``. Used as the periodic activation throughout DAC.

    Attributes:
        alpha (nn.Parameter): Frequency parameter of shape [1, channels, 1].
    '''

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha
        shape = x.shape
        x = x.reshape(shape[0], shape[1], -1)
        x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
        return x.reshape(shape)


def _init_conv1d(conv: nn.Conv1d) -> None:
    nn.init.trunc_normal_(conv.weight, std=0.02)
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0.0)


def _make_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    activation: Optional[BasicModel] = None,
) -> ConvBlock:
    '''
    Builds a weight-normalized 1D ConvBlock with no norm and no dropout.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int): Kernel size of the underlying Conv1d.
        stride (int, optional): Stride. Defaults to 1.
        padding (int, optional): Padding. Defaults to 0.
        dilation (int, optional): Dilation. Defaults to 1.
        activation (BasicModel, optional): Activation applied before the conv
            (pre_norm=True), e.g. ``Snake1d(in_channels)`` for DAC's
            ``Snake1d -> WNConv1d`` pattern. None gives a bare ``WNConv1d``.

    Returns:
        ConvBlock: Block whose ``conv`` is a weight-normalized Conv1d.
    '''
    block = ConvBlock(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        dim=1,
        norm=None,
        activation=activation,
        dropout=0.0,
        pre_norm=activation is not None,
    )
    _init_conv1d(block.conv)
    block.conv = nn.utils.parametrizations.weight_norm(block.conv)
    return block


def _wn_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> ConvBlock:
    '''A bare weight-normalized Conv1d wrapped in a ConvBlock (no activation, norm or dropout).'''
    return _make_conv_block(
        in_channels, out_channels, kernel_size,
        stride=stride, padding=padding, dilation=dilation, activation=None,
    )


def _snake_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> ConvBlock:
    '''DAC's ``Snake1d -> WNConv1d`` pair wrapped in a single ConvBlock.'''
    return _make_conv_block(
        in_channels, out_channels, kernel_size,
        stride=stride, padding=padding, dilation=dilation,
        activation=Snake1d(in_channels),
    )


class DACResidualUnit(BasicModel):
    '''
    DAC dilated residual unit.

    Two ``Snake1d -> WNConv1d`` pairs (a dilated 7-tap conv and a 1x1 conv) with
    a residual connection. The residual path is center-cropped when the conv
    output is shorter than the input.

    Attributes:
        block (nn.Sequential): Two Snake+WNConv ConvBlocks.
    '''

    def __init__(self, dim: int = 16, dilation: int = 1):
        '''
        Args:
            dim (int, optional): Number of channels. Defaults to 16.
            dilation (int, optional): Dilation of the 7-tap conv. Defaults to 1.
        '''
        super().__init__()
        padding = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            _snake_conv_block(dim, dim, kernel_size=7, dilation=dilation, padding=padding),
            _snake_conv_block(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        padding = (x.shape[-1] - y.shape[-1]) // 2
        if padding > 0:
            x = x[..., padding:-padding]
        return x + y


class DACEncoderBlock(BasicModel):
    '''
    DAC encoder block: three dilated residual units (dilations 1, 3, 9),
    a Snake activation and a strided convolution that doubles the channels.

    Attributes:
        block (nn.Sequential): Residual units followed by the downsampling Snake+WNConv pair.
    '''

    def __init__(self, dim: int = 16, stride: int = 1):
        '''
        Args:
            dim (int, optional): Output channels; the residual units run at ``dim // 2``. Defaults to 16.
            stride (int, optional): Temporal downsampling factor. Defaults to 1.
        '''
        super().__init__()
        self.block = nn.Sequential(
            DACResidualUnit(dim // 2, dilation=1),
            DACResidualUnit(dim // 2, dilation=3),
            DACResidualUnit(dim // 2, dilation=9),
            _snake_conv_block(
                dim // 2, dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DACEncoder(BasicModel):
    '''
    DAC waveform encoder: 1 -> d_model conv, one EncoderBlock per stride
    (channels double after each block), then a final Snake+conv projection to d_latent.

    Attributes:
        block (nn.Sequential): The encoder layers.
        enc_dim (int): Channel count after the last encoder block (before the projection).
    '''

    def __init__(
        self,
        d_model: int = 64,
        strides: Optional[List[int]] = None,
        d_latent: int = 64,
    ):
        '''
        Args:
            d_model (int, optional): Base channel count. Defaults to 64.
            strides (List[int], optional): Temporal downsampling of each encoder block.
                Defaults to [2, 4, 8, 8].
            d_latent (int, optional): Output latent channels. Defaults to 64.
        '''
        super().__init__()
        strides = [2, 4, 8, 8] if strides is None else list(strides)

        blocks = [_wn_conv_block(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            blocks.append(DACEncoderBlock(d_model, stride=stride))
        blocks.append(_snake_conv_block(d_model, d_latent, kernel_size=3, padding=1))

        self.block = nn.Sequential(*blocks)
        self.enc_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DACDecoderBlock(BasicModel):
    '''
    DAC decoder block: Snake, strided transposed conv (upsampling), then three
    dilated residual units (dilations 1, 3, 9).

    Attributes:
        block (nn.Sequential): Snake, weight-normalized ConvTranspose1d, residual units.
    '''

    def __init__(self, input_dim: int = 16, output_dim: int = 8, stride: int = 1):
        '''
        Args:
            input_dim (int, optional): Input channels. Defaults to 16.
            output_dim (int, optional): Output channels. Defaults to 8.
            stride (int, optional): Temporal upsampling factor. Defaults to 1.
        '''
        super().__init__()
        transpose = nn.ConvTranspose1d(
            input_dim,
            output_dim,
            kernel_size=2 * stride,
            stride=stride,
            padding=math.ceil(stride / 2),
        )
        transpose = nn.utils.parametrizations.weight_norm(transpose)
        self.block = nn.Sequential(
            Snake1d(input_dim),
            transpose,
            DACResidualUnit(output_dim, dilation=1),
            DACResidualUnit(output_dim, dilation=3),
            DACResidualUnit(output_dim, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DACDecoder(BasicModel):
    '''
    DAC latent decoder: 1x1x7 conv, one DecoderBlock per rate (channels halve
    after each block), then a final Snake+conv and tanh output.

    Attributes:
        model (nn.Sequential): The decoder layers.
    '''

    def __init__(
        self,
        input_channel: int,
        channels: int,
        rates: Optional[List[int]] = None,
        d_out: int = 1,
    ):
        '''
        Args:
            input_channel (int): Number of latent channels.
            channels (int): Base channel count before upsampling blocks.
            rates (List[int], optional): Temporal upsampling of each decoder block.
                Defaults to [8, 8, 4, 2].
            d_out (int, optional): Output audio channels. Defaults to 1.
        '''
        super().__init__()
        rates = [8, 8, 4, 2] if rates is None else list(rates)

        layers = [_wn_conv_block(input_channel, channels, kernel_size=7, padding=3)]
        for i, stride in enumerate(rates):
            input_dim = channels // 2 ** i
            output_dim = channels // 2 ** (i + 1)
            layers.append(DACDecoderBlock(input_dim, output_dim, stride))

        output_channels = channels // 2 ** len(rates)
        layers += [
            _snake_conv_block(output_channels, d_out, kernel_size=7, padding=3),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ResidualVectorQuantize(BasicModel):
    '''
    Residual vector quantizer (SoundStream / DAC).

    Attributes:
        n_codebooks (int): Number of vector quantizers.
        codebook_dim (List[int]): Codebook dimension of each quantizer.
        codebook_size (int): Number of entries in each codebook.
        quantizers (nn.ModuleList): The per-stage VectorQuantize modules.
        quantizer_dropout (float): Fraction of the batch that uses a random number of
            quantizers during training.
    '''

    def __init__(
        self,
        input_dim: int = 512,
        n_codebooks: int = 9,
        codebook_size: int = 1024,
        codebook_dim: Union[int, List[int]] = 8,
        quantizer_dropout: float = 0.0,
    ):
        '''
        Args:
            input_dim (int, optional): Channels of the quantizer input/output. Defaults to 512.
            n_codebooks (int, optional): Number of residual quantizers. Defaults to 9.
            codebook_size (int, optional): Entries per codebook. Defaults to 1024.
            codebook_dim (Union[int, List[int]], optional): Codebook dimension, shared or per codebook. Defaults to 8.
            quantizer_dropout (float, optional): Fraction of the batch using a random number of
                quantizers in training mode. Defaults to 0.0.
        '''
        super().__init__()
        if isinstance(codebook_dim, int):
            codebook_dim = [codebook_dim for _ in range(n_codebooks)]
        codebook_dim = list(codebook_dim)
        if len(codebook_dim) != n_codebooks:
            raise ValueError(
                f'codebook_dim must be an int or a list of length n_codebooks={n_codebooks}, '
                f'got length {len(codebook_dim)}'
            )

        self.n_codebooks = n_codebooks
        self.codebook_dim = codebook_dim
        self.codebook_size = codebook_size

        self.quantizers = nn.ModuleList([
            VectorQuantize(input_dim, codebook_size, codebook_dim[i])
            for i in range(n_codebooks)
        ])
        self.quantizer_dropout = quantizer_dropout

    def forward(self, z: torch.Tensor, n_quantizers: Optional[int] = None):
        '''
        Quantizes z with residual vector quantization.

        Args:
            z (torch.Tensor): Input of shape [B, D, T].
            n_quantizers (int, optional): Number of quantizers to use in eval mode.
                In training mode this is overridden by quantizer dropout. Defaults to None.

        Returns:
            Tuple: ``z_q`` [B, D, T], ``codes`` [B, N, T], ``latents`` [B, sum(codebook_dim), T],
                ``commitment_loss`` (scalar), ``codebook_loss`` (scalar).
        '''
        z_q = 0
        residual = z
        commitment_loss = 0
        codebook_loss = 0

        codebook_indices = []
        latents = []

        if n_quantizers is None:
            n_quantizers = self.n_codebooks
        if not self.training and not (1 <= n_quantizers <= self.n_codebooks):
            raise ValueError(
                f'n_quantizers must be in [1, {self.n_codebooks}] in eval mode, got {n_quantizers}'
            )

        if self.training:
            n_quantizers = torch.ones((z.shape[0],)) * self.n_codebooks + 1
            dropout = torch.randint(1, self.n_codebooks + 1, (z.shape[0],))
            n_dropout = int(z.shape[0] * self.quantizer_dropout)
            n_quantizers[:n_dropout] = dropout[:n_dropout]
            n_quantizers = n_quantizers.to(z.device)

        for i, quantizer in enumerate(self.quantizers):
            if not self.training and i >= n_quantizers:
                break

            z_q_i, commitment_loss_i, codebook_loss_i, indices_i, z_e_i = quantizer(residual)

            # Mask that drops quantizer i for the batch elements using fewer quantizers.
            mask = torch.full((z.shape[0],), fill_value=i, device=z.device) < n_quantizers
            z_q = z_q + z_q_i * mask[:, None, None]
            residual = residual - z_q_i

            commitment_loss = commitment_loss + (commitment_loss_i * mask).mean()
            codebook_loss = codebook_loss + (codebook_loss_i * mask).mean()

            codebook_indices.append(indices_i)
            latents.append(z_e_i)

        codes = torch.stack(codebook_indices, dim=1)
        latents = torch.cat(latents, dim=1)

        return z_q, codes, latents, commitment_loss, codebook_loss

    def from_codes(self, codes: torch.Tensor):
        '''
        Reconstructs the quantized continuous representation from codebook indices.

        Args:
            codes (torch.Tensor): [B, N, T] codebook indices.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``z_q`` [B, D, T],
                projected latents [B, sum(codebook_dim), T] and ``codes``.
        '''
        z_q = 0.0
        z_p = []
        n_codebooks = codes.shape[1]
        for i in range(n_codebooks):
            z_p_i = self.quantizers[i].decode_code(codes[:, i, :])
            z_p.append(z_p_i)

            z_q_i = self.quantizers[i].out_proj(z_p_i)
            z_q = z_q + z_q_i
        return z_q, torch.cat(z_p, dim=1), codes

    def from_latents(self, latents: torch.Tensor):
        '''
        Quantizes projected latents (the concatenated outputs of each quantizer's
        ``in_proj``) and reconstructs the quantized continuous representation.

        Args:
            latents (torch.Tensor): [B, sum(codebook_dim), T] projected latents.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``z_q`` [B, D, T],
                projected latents [B, sum(codebook_dim), T] and ``codes`` [B, N, T].
        '''
        z_q = 0
        z_p = []
        codes = []
        dims = [0]
        for quantizer in self.quantizers:
            dims.append(dims[-1] + quantizer.codebook_dim)

        n_codebooks = max(i for i, dim in enumerate(dims) if dim <= latents.shape[1])
        for i in range(n_codebooks):
            j, k = dims[i], dims[i + 1]
            z_p_i, codes_i = self.quantizers[i].decode_latents(latents[:, j:k, :])
            z_p.append(z_p_i)
            codes.append(codes_i)

            z_q_i = self.quantizers[i].out_proj(z_p_i)
            z_q = z_q + z_q_i

        return z_q, torch.cat(z_p, dim=1), torch.stack(codes, dim=1)


@dataclass
class DACOutput(AutoencoderOutput):
    '''
    Output of a DAC pass.

    Inherits the common fields of ``AutoencoderOutput`` (``reconstruction``,
    ``latent``, ``codes``, ``hidden_states``, ``losses``, ``aux``) and adds
    DAC's concatenated residual-quantizer latents.

    Attributes:
        latents (torch.Tensor, optional): Concatenated per-quantizer latent
            projections [B, sum(codebook_dim), T_latent] returned by the
            residual vector quantizer.
    '''
    latents: Optional[torch.Tensor] = None


class DAC(AudioAutoencoder):
    '''
    Descript Audio Codec (DAC).

    A convolutional encoder/decoder pair with a residual vector quantizer. The
    44.1 kHz configuration downsamples the waveform by 512 and splits the latent
    into 9 codebooks of 1024 entries (8-dimensional projections) per frame.

    Implements the ``AudioAutoencoder`` interface: ``encode`` returns a
    ``DACOutput`` (housing ``latent``, ``codes``, ``hidden_states``, ``latents``
    and quantization ``losses``), ``decode`` accepts either the latent tensor or
    an encoder output, and ``forward`` returns a ``DACOutput`` whose
    ``reconstruction`` is cropped back to the input length.

    Convolutions are built from ``codon.block.conv.ConvBlock``: the reference's
    ``Snake1d -> WNConv1d`` pairs are single ConvBlocks with a ``Snake1d``
    activation and a weight-normalized ``conv``.

    Attributes:
        encoder (DACEncoder): Waveform encoder.
        quantizer (ResidualVectorQuantize): Residual vector quantizer.
        decoder (DACDecoder): Waveform decoder.
        hop_length (int): Input samples per latent frame (product of ``encoder_rates``).
        latent_dim (int): Latent channels.
        n_codebooks (int): Number of codebooks.
        codebook_size (int): Entries per codebook.
        codebook_dim (Union[int, List[int]]): Codebook dimension(s).
        sample_rate (int): Expected audio sample rate.
    '''

    def __init__(
        self,
        encoder_dim: int = 64,
        encoder_rates: Optional[List[int]] = None,
        latent_dim: Optional[int] = None,
        decoder_dim: int = 1536,
        decoder_rates: Optional[List[int]] = None,
        n_codebooks: int = 9,
        codebook_size: int = 1024,
        codebook_dim: Union[int, List[int]] = 8,
        quantizer_dropout: float = 0.0,
        sample_rate: int = 44100,
    ):
        '''
        Args:
            encoder_dim (int, optional): Base encoder channel count. Defaults to 64.
            encoder_rates (List[int], optional): Per-block downsampling factors.
                Defaults to [2, 4, 8, 8].
            latent_dim (int, optional): Latent channels. Defaults to
                ``encoder_dim * 2 ** len(encoder_rates)``.
            decoder_dim (int, optional): Base decoder channel count. Defaults to 1536.
            decoder_rates (List[int], optional): Per-block upsampling factors.
                Defaults to [8, 8, 4, 2].
            n_codebooks (int, optional): Number of residual quantizers. Defaults to 9.
            codebook_size (int, optional): Entries per codebook. Defaults to 1024.
            codebook_dim (Union[int, List[int]], optional): Codebook dimension(s). Defaults to 8.
            quantizer_dropout (float, optional): Fraction of the training batch that uses a
                random number of quantizers. Defaults to 0.0.
            sample_rate (int, optional): Expected audio sample rate. Defaults to 44100.
        '''
        super().__init__()

        encoder_rates = [2, 4, 8, 8] if encoder_rates is None else list(encoder_rates)
        decoder_rates = [8, 8, 4, 2] if decoder_rates is None else list(decoder_rates)

        self.encoder_dim = encoder_dim
        self.encoder_rates = encoder_rates
        self.decoder_dim = decoder_dim
        self.decoder_rates = decoder_rates
        self.sample_rate = sample_rate

        if latent_dim is None:
            latent_dim = encoder_dim * (2 ** len(encoder_rates))
        self.latent_dim = latent_dim
        self.latent_channels = latent_dim

        self.hop_length = math.prod(encoder_rates) if encoder_rates else 1

        self.encoder = DACEncoder(encoder_dim, encoder_rates, latent_dim)

        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.quantizer = ResidualVectorQuantize(
            input_dim=latent_dim,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            quantizer_dropout=quantizer_dropout,
        )

        self.decoder = DACDecoder(latent_dim, decoder_dim, decoder_rates)

    def encode(
        self,
        x: torch.Tensor,
        n_quantizers: Optional[int] = None,
    ) -> DACOutput:
        '''
        Encodes audio into quantized latents and codebook indices.

        Args:
            x (torch.Tensor): Audio of shape [B, 1, T] (already padded to a multiple of ``hop_length``).
            n_quantizers (int, optional): Number of quantizers to use. Defaults to None (all).

        Returns:
            DACOutput: Output with ``latent`` (quantized z) [B, latent_dim, T / hop_length],
                ``codes`` [B, n_quantizers, T / hop_length], ``hidden_states`` (encoder
                output before quantization), ``latents`` [B, sum(codebook_dim), T / hop_length],
                ``losses`` containing ``'vq/commitment_loss'`` and ``'vq/codebook_loss'``,
                and ``aux['length']`` equal to the input length.
        '''
        z_e = self.encoder(x)
        z, codes, latents, commitment_loss, codebook_loss = self.quantizer(z_e, n_quantizers)
        return DACOutput(
            latent=z,
            codes=codes,
            hidden_states=z_e,
            latents=latents,
            losses={
                'vq/commitment_loss': commitment_loss,
                'vq/codebook_loss': codebook_loss,
            },
            aux={'length': x.shape[-1]},
        )

    def decode(
        self,
        latent: Union[torch.Tensor, AutoencoderOutput],
        **kwargs,
    ) -> torch.Tensor:
        '''
        Decodes quantized latents back to audio.

        Args:
            latent (Union[torch.Tensor, AutoencoderOutput]): [B, latent_dim, T_latent] quantized
                latent tensor, or a ``DACOutput`` / ``AutoencoderOutput`` carrying ``latent``.
            **kwargs: Ignored (accepted for interface compatibility).

        Returns:
            torch.Tensor: Audio of shape [B, 1, T_latent * hop_length].
        '''
        z = self._extract_latent(latent)
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
        sample_rate: Optional[int] = None,
        n_quantizers: Optional[int] = None,
    ) -> DACOutput:
        '''
        Runs the full encode-quantize-decode pass.

        Args:
            x (torch.Tensor): Audio of shape [B, 1, T].
            sample_rate (int, optional): Sample rate of the audio. Defaults to None.
            n_quantizers (int, optional): Number of quantizers to use. Defaults to None (all).

        Returns:
            DACOutput: Output with ``reconstruction`` (cropped to the original
                length), ``latent``, ``codes``, ``hidden_states``, ``latents``,
                ``losses`` and ``aux``.
        '''
        length = x.shape[-1]
        padded = self.preprocess(x, sample_rate)
        output = self.encode(padded, n_quantizers=n_quantizers)
        output.reconstruction = self.decode(output)[..., :length]
        output.aux['length'] = length
        return output


def _map_conv_tail(prefix: str, tail: str, wrapped: bool) -> Optional[str]:
    '''Maps a legacy weight_norm Conv1d parameter name (weight_g/weight_v/bias) onto this implementation.'''
    base = f'{prefix}.conv' if wrapped else prefix
    if tail == 'weight_g':
        return f'{base}.parametrizations.weight.original0'
    if tail == 'weight_v':
        return f'{base}.parametrizations.weight.original1'
    if tail == 'bias':
        return f'{base}.bias'
    return None


def _remap_residual(prefix: str, sub: List[str]) -> Optional[str]:
    '''Maps a reference ResidualUnit key; sub is the path after the residual unit prefix
    (``['block', r, tail]`` where r indexes the reference's [Snake, Conv, Snake, Conv]).'''
    if len(sub) < 2 or sub[0] != 'block' or not sub[1].isdigit():
        return None
    r = int(sub[1])
    tail = sub[2:]
    if r in (0, 2) and tail == ['alpha']:
        return f'{prefix}.block.{r // 2}.act.alpha'
    if r in (1, 3) and len(tail) == 1:
        mapped = _map_conv_tail(f'{prefix}.block.{r // 2}', tail[0], wrapped=True)
        return mapped
    return None


def _remap_one_key(key: str) -> Optional[str]:
    '''Maps one reference DAC state_dict key onto this implementation's naming.'''
    if key.startswith('module.'):
        key = key[len('module.'):]

    parts = key.split('.')
    tail = parts[-1]

    # Quantizer projections (WeightNorm Conv1d -> ConvBlock in our implementation).
    if len(parts) == 5 and parts[0] == 'quantizer' and parts[1] == 'quantizers' \
            and parts[3] in ('in_proj', 'out_proj'):
        prefix = '.'.join(parts[:4])
        mapped = _map_conv_tail(prefix, tail, wrapped=True)
        return mapped if mapped is not None else key

    # Encoder: ConvBlock-wrapped convs and activations.
    if len(parts) >= 4 and parts[0] == 'encoder' and parts[1] == 'block' and parts[2].isdigit():
        idx = int(parts[2])
        rest = parts[3:]

        if len(rest) == 1:
            # Top-level entry of encoder.block.{idx}:
            # idx 0 is the initial conv; the last two entries are the final Snake1d and WNConv1d.
            if rest[0] == 'alpha':
                return f'encoder.block.{idx}.act.alpha'
            # The final Snake1d + WNConv1d pair becomes one ConvBlock at idx - 1.
            target_idx = idx if idx == 0 else idx - 1
            mapped = _map_conv_tail(f'encoder.block.{target_idx}', rest[0], wrapped=True)
            return mapped if mapped is not None else key

        if rest[0] == 'block' and rest[1].isdigit():
            eb = rest[1]
            sub = rest[2:]
            if eb in ('0', '1', '2'):
                prefix = f'encoder.block.{idx}.block.{eb}'
                mapped = _remap_residual(prefix, sub)
                return mapped if mapped is not None else key
            if eb == '3' and sub == ['alpha']:
                return f'encoder.block.{idx}.block.3.act.alpha'
            if eb == '4' and len(sub) == 1:
                mapped = _map_conv_tail(f'encoder.block.{idx}.block.3', sub[0], wrapped=True)
                return mapped if mapped is not None else key
            return key

        return key

    # Decoder: ConvBlock-wrapped convs, Snake, and ConvTranspose1d.
    if len(parts) >= 4 and parts[0] == 'decoder' and parts[1] == 'model' and parts[2].isdigit():
        idx = int(parts[2])
        rest = parts[3:]

        if len(rest) == 1:
            # Top-level entry of decoder.model.{idx}: first conv (idx 0) or final Snake1d + WNConv1d.
            if rest[0] == 'alpha':
                return f'decoder.model.{idx}.act.alpha'
            target_idx = idx if idx == 0 else idx - 1
            mapped = _map_conv_tail(f'decoder.model.{target_idx}', rest[0], wrapped=True)
            return mapped if mapped is not None else key

        if rest[0] == 'block' and rest[1].isdigit():
            eb = int(rest[1])
            sub = rest[2:]
            if eb == 0:
                # Snake1d before the transposed conv: same path in our implementation.
                return key
            if eb == 1 and len(sub) == 1:
                # Parametrized ConvTranspose1d: no ConvBlock wrapper.
                mapped = _map_conv_tail(f'decoder.model.{idx}.block.1', sub[0], wrapped=False)
                return mapped if mapped is not None else key
            if eb in (2, 3, 4):
                prefix = f'decoder.model.{idx}.block.{eb}'
                mapped = _remap_residual(prefix, sub)
                return mapped if mapped is not None else key
            return key

        return key

    return key


def remap_dac_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    '''
    Maps the key names of an official Descript Audio Codec state_dict (legacy
    weight_norm ``weight_g`` / ``weight_v``) onto this implementation's naming
    (ConvBlock-wrapped convs with parametrized weight normalization).

    Args:
        state_dict (Dict[str, torch.Tensor]): The original weight dictionary.

    Returns:
        Dict[str, torch.Tensor]: A new dictionary with remapped key names (the input is not
            modified). Unknown keys are passed through unchanged.
    '''
    remapped = {}
    for key, value in state_dict.items():
        new_key = _remap_one_key(key)
        remapped[new_key] = value
    return remapped
