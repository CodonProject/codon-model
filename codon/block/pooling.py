from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel

from codon.block.conv import ConvBlock


class AttentiveStatisticsPooling(BasicModel):
    '''Attentive statistics pooling over time.

    Computes attention weights over frames (optionally with global context
    features or frame lengths) and returns the weighted mean and standard
    deviation concatenated along the channel dimension: ``[B, 2 * channels]``.

    Args:
        channels: Number of input channels.
        attention_channels: Hidden channels of the attention network.
        global_context: Whether to append global mean/std to the attention input.
        eps: Numerical epsilon for standard deviation.
        dropout: Dropout in the attention convolution block.
    '''

    def __init__(
        self,
        channels: int,
        attention_channels: int = 128,
        global_context: bool = True,
        eps: float = 1e-12,
        dropout: float = 0.0,
    ):
        super().__init__()
        channels = int(channels)
        attention_channels = int(attention_channels)
        if channels <= 0 or attention_channels <= 0:
            raise ValueError('channels and attention_channels must be positive')
        self.channels = channels
        self.attention_channels = attention_channels
        self.global_context = bool(global_context)
        self.eps = float(eps)
        in_channels = channels * 3 if self.global_context else channels
        self.tdnn = ConvBlock(
            in_channels, attention_channels, kernel_size=1, padding=0, bias=True,
            dim=1, norm='batch', activation='relu', dropout=dropout,
            act_before_norm=True,
        )
        self.tanh = nn.Tanh()
        self.conv = nn.Conv1d(attention_channels, channels, kernel_size=1)

    @staticmethod
    def _length_mask(lengths, batch_size, seq_len, device):
        if lengths is None:
            return None
        lengths = torch.as_tensor(lengths, device=device)
        if lengths.ndim != 1 or lengths.shape[0] != batch_size:
            raise ValueError(f'lengths must have shape [{batch_size}], got {tuple(lengths.shape)}')
        if torch.any(lengths < 1) or torch.any(lengths > seq_len):
            raise ValueError(f'lengths must be in [1, {seq_len}]')
        return torch.arange(seq_len, device=device).unsqueeze(0) < lengths.long().unsqueeze(1)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f'AttentiveStatisticsPooling expects [B, C, T] input, got {x.ndim}D')
        if x.shape[1] != self.channels:
            raise ValueError(f'AttentiveStatisticsPooling expects {self.channels} channels, got {x.shape[1]}')
        batch, _, seq_len = x.shape
        if seq_len == 0:
            raise ValueError('input sequence length must be positive')

        mask = self._length_mask(lengths, batch, seq_len, x.device)
        if mask is None:
            mean = x.mean(dim=-1, keepdim=True)
            variance = x.var(dim=-1, keepdim=True, unbiased=False)
        else:
            weights = mask.unsqueeze(1).to(dtype=x.dtype)
            denominator = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mean = (x * weights).sum(dim=-1, keepdim=True) / denominator
            variance = (weights * (x - mean).pow(2)).sum(dim=-1, keepdim=True) / denominator
        std = variance.clamp_min(self.eps).sqrt()

        if self.global_context:
            attn_input = torch.cat(
                [x, mean.expand(-1, -1, seq_len), std.expand(-1, -1, seq_len)], dim=1
            )
        else:
            attn_input = x
        attention = self.conv(self.tanh(self.tdnn(attn_input)))
        if mask is not None:
            attention = attention.masked_fill(~mask.unsqueeze(1), float('-inf'))
        alpha = F.softmax(attention, dim=-1)

        pooled_mean = (alpha * x).sum(dim=-1)
        pooled_variance = (alpha * (x - pooled_mean.unsqueeze(-1)).pow(2)).sum(dim=-1)
        pooled_std = pooled_variance.clamp_min(self.eps).sqrt()
        return torch.cat([pooled_mean, pooled_std], dim=1)
