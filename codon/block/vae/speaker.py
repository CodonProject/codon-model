"""Reference speaker encoder."""
import torch
from torch import nn
from torch.nn import functional as F




class _TDNN(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv1d(width, width, 1), nn.SiLU())
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation),
            nn.SiLU(), nn.Conv1d(width, width, 1),
        )
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Sequential(nn.Linear(width, width // 4), nn.SiLU(),
                                  nn.Linear(width // 4, width), nn.Sigmoid())

    def forward(self, x, mask):
        # Mask again before temporal mixing so padded biases cannot leak inward.
        y = self.pre(x) * mask
        y = self.net(y)
        y = self.norm(y.transpose(1, 2)).transpose(1, 2) * mask
        pooled = y.sum(-1) / mask.sum(-1)
        return x + y * self.gate(pooled).unsqueeze(-1)


class SpeakerEmbedder(nn.Module):
    """16 kHz mono reference [B,T] or [B,1,T] -> unit vectors [B,192]."""

    def __init__(self, embedding_dim=192, width=256):
        super().__init__()
        from torchaudio.transforms import MelSpectrogram
        self.embedding_dim = embedding_dim
        self.mel = MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400,
                                  hop_length=160, n_mels=80, pad_mode="constant",
                                  mel_scale="slaney", norm="slaney")
        self.stem = nn.Sequential(nn.Conv1d(80, width, 5, padding=2), nn.SiLU())
        self.blocks = nn.ModuleList(_TDNN(width, d) for d in (2, 3, 4))
        self.aggregate = nn.Sequential(nn.Conv1d(3 * width, 384, 1), nn.SiLU())
        self.attention = nn.Sequential(nn.Conv1d(384, 128, 1), nn.Tanh(),
                                       nn.Conv1d(128, 384, 1))
        self.out = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, embedding_dim))

    def forward(self, waveform, lengths=None):
        if waveform.ndim == 3 and waveform.size(1) == 1:
            waveform = waveform[:, 0]
        if waveform.ndim != 2 or not waveform.size(1):
            raise ValueError("expected nonempty mono waveform [B,T] or [B,1,T]")
        batch, size = waveform.shape
        if lengths is None:
            lengths = waveform.new_full((batch,), size, dtype=torch.long)
        else:
            lengths = torch.as_tensor(lengths, device=waveform.device)
            if lengths.shape != (batch,) or ((lengths < 1) | (lengths > size)).any():
                raise ValueError("lengths must contain one valid sample count per clip")
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            pad = torch.arange(size, device=waveform.device) >= lengths[:, None]
            x = self.mel(waveform.float().masked_fill(pad, 0)).clamp_min(1e-8).log()
            centers = torch.arange(x.size(-1), device=x.device) * 160
            mask = (centers < lengths[:, None]).unsqueeze(1)
            x = (x - (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)) * mask
        x = self.stem(x) * mask
        levels = []
        for block in self.blocks:
            x = block(x, mask)
            levels.append(x)
        x = self.aggregate(torch.cat(levels, dim=1))
        scores = self.attention(x).float().masked_fill(~mask, -torch.inf)
        weights = scores.softmax(-1)
        mean = (weights * x).sum(-1)
        variance = (weights * (x - mean.unsqueeze(-1)).square()).sum(-1)
        stats = torch.cat((mean, variance.clamp_min(1e-6).sqrt()), dim=1)
        return F.normalize(self.out(stats).float(), dim=1)
