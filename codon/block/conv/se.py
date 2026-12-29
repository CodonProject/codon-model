import torch
import torch.nn as nn
from codon.base import BasicModel


class SEBlock(BasicModel):
    '''Squeeze-and-Excitation block for 1D, 2D and 3D feature maps.

    Args:
        channels: Number of input channels.
        reduction: Channel reduction ratio. The bottleneck has ``max(1, channels // reduction)`` channels.
        dim: Number of spatial dimensions (1, 2 or 3). Defaults to 2 for backwards compatibility.
        bias: Whether to use bias in the excitation linear layers.
    '''

    def __init__(self, channels, reduction=16, dim=2, bias=False):
        super().__init__()
        channels = int(channels)
        reduction = int(reduction)
        dim = int(dim)
        if channels <= 0:
            raise ValueError(f'channels must be positive, got {channels}')
        if reduction <= 0:
            raise ValueError(f'reduction must be positive, got {reduction}')
        if dim not in (1, 2, 3):
            raise ValueError(f'dim must be 1, 2 or 3, got {dim}')
        self.channels = channels
        self.reduction = reduction
        self.dim = dim
        hidden_channels = max(1, channels // reduction)

        # Squeeze
        pool_cls = {1: nn.AdaptiveAvgPool1d, 2: nn.AdaptiveAvgPool2d, 3: nn.AdaptiveAvgPool3d}[dim]
        self.avg_pool = pool_cls(1)

        # Excitation
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden_channels, bias=bias),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, channels, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x, lengths=None):
        '''
        Args:
            x: Input tensor ``[B, C, *spatial]``.
            lengths: Optional 1D lengths in frames ``[B]`` for masked mean pooling (1D only).
        '''
        if x.ndim != self.dim + 2:
            raise ValueError(f'SEBlock(dim={self.dim}) expects {self.dim + 2}D input, got {x.ndim}D')
        b, c = x.shape[:2]
        if c != self.channels:
            raise ValueError(f'SEBlock expects {self.channels} channels, got {c}')

        if lengths is not None:
            if self.dim != 1:
                raise ValueError('lengths is only supported for 1D SEBlock')
            lengths = torch.as_tensor(lengths, device=x.device)
            if lengths.ndim != 1 or lengths.shape[0] != b:
                raise ValueError(f'lengths must have shape [{b}], got {tuple(lengths.shape)}')
            t = x.shape[-1]
            if torch.any(lengths < 1) or torch.any(lengths > t):
                raise ValueError(f'lengths must be in [1, {t}]')
            mask = torch.arange(t, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            weights = mask.unsqueeze(1).to(dtype=x.dtype)
            z = (x * weights).sum(dim=-1) / mask.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=x.dtype)
        else:
            # Squeeze: (B,C,*spatial) -> (B,C,1,...,1) -> (B,C)
            z = self.avg_pool(x).reshape(b, c)

        # Excitation: (B,C) -> (B,C)
        s = self.fc(z).reshape((b, c) + (1,) * self.dim)

        # Scale: (B,C,*spatial) * (B,C,1,...,1)
        return x * s
