"""Spatial Gaussian VAE for RGB tensors scaled to [-1, 1]."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ImagePosterior:
    mean: torch.Tensor
    logvar: torch.Tensor

    def sample(self):
        return self.mean + torch.randn_like(self.mean) * (0.5 * self.logvar).exp()

    def kl(self):
        """Mean KL per latent element against a unit Gaussian."""
        lv = self.logvar.float()
        return 0.5 * (self.mean.float().square() + lv.exp() - 1 - lv).mean()


class _Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(16, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(16, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class _WindowBlock(nn.Module):
    """Local bidirectional attention with convolution across window boundaries."""

    def __init__(self, channels, window=8):
        super().__init__()
        self.window = window
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.layer = nn.TransformerEncoderLayer(
            channels, nhead=channels // 64, dim_feedforward=4 * channels,
            activation="gelu", batch_first=True, norm_first=True, dropout=0.0,
        )

    def forward(self, x):
        x = x + self.position(x)
        b, c, h, w = x.shape
        k = self.window
        dh, dw = -h % k, -w % k
        rows, cols = (h + dh) // k, (w + dw) // k

        def partition(t):
            t = t.reshape(b, -1, rows, k, cols, k)
            return t.permute(0, 2, 4, 3, 5, 1).reshape(b * rows * cols, k * k, -1)

        mask = None
        if dh or dw:
            padding = torch.zeros((b, 1, h, w), device=x.device, dtype=torch.bool)
            mask = partition(F.pad(padding, (0, dw, 0, dh), value=True)).squeeze(-1)
            x = F.pad(x, (0, dw, 0, dh))
        tokens = self.layer(partition(x), src_key_padding_mask=mask)
        x = tokens.reshape(b, rows, cols, k, k, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, c, h + dh, w + dw)[..., :h, :w]


class TinyImageVAE(nn.Module):
    """16x spatial compression. Forward returns (reconstruction, posterior)."""

    stride = 16

    def __init__(self, latent_dim=32, channels=(64, 96, 160, 256, 384), depth=4):
        super().__init__()
        if (len(channels) != 5 or any(c <= 0 or c % 16 for c in channels)
                or channels[-1] % 64 or depth < 0 or latent_dim <= 0):
            raise ValueError("expected five widths divisible by 16, final width divisible by 64, "
                             "positive latent_dim and nonnegative depth")
        self.latent_dim = latent_dim
        first, last = channels[0], channels[-1]
        enc = [nn.Conv2d(3, first, 3, padding=1), _Residual(first)]
        for a, b in zip(channels, channels[1:]):
            enc.extend([nn.Conv2d(a, b, 3, stride=2, padding=1), _Residual(b)])
        enc.extend(_WindowBlock(last) for _ in range(depth))
        enc.extend([nn.GroupNorm(16, last), nn.SiLU(), nn.Conv2d(last, 2 * latent_dim, 1)])
        self.encoder = nn.Sequential(*enc)

        dec = [nn.Conv2d(latent_dim, last, 1)]
        dec.extend(_WindowBlock(last) for _ in range(depth))
        dec.append(_Residual(last))
        for a, b in zip(channels[:0:-1], channels[-2::-1]):
            dec.extend([nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                        nn.Conv2d(a, b, 3, padding=1), _Residual(b)])
        dec.extend([nn.GroupNorm(16, first), nn.SiLU(), nn.Conv2d(first, 3, 3, padding=1),
                    nn.Tanh()])
        self.decoder = nn.Sequential(*dec)

    def encode(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 1:
            raise ValueError("expected RGB [B,3,H,W]")
        h, w = image.shape[-2:]
        image = F.pad(image, (0, -w % self.stride, 0, -h % self.stride), mode="replicate")
        mean, logvar = self.encoder(image).chunk(2, dim=1)
        return ImagePosterior(mean, logvar.clamp(-20, 10))

    def decode(self, latent, output_size=None):
        if latent.ndim != 4 or latent.shape[1] != self.latent_dim:
            raise ValueError("invalid image latent shape")
        if output_size is None:
            return self.decoder(latent)
        h, w = output_size
        if h <= 0 or w <= 0 or ((h + 15) // 16, (w + 15) // 16) != latent.shape[-2:]:
            raise ValueError("output_size is incompatible with the latent grid")
        return self.decoder(latent)[..., :h, :w]

    def forward(self, image, sample=None):
        posterior = self.encode(image)
        if sample is None:
            sample = self.training
        z = posterior.sample() if sample else posterior.mean
        return self.decode(z, image.shape[-2:]), posterior

