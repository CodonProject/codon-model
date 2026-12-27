"""Reference speaker encoder and optional conditioning for the research audio VAE."""
import torch
from torch import nn
from torch.nn import functional as F

from .losses import check_audio_budget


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


class SpeakerAudioVAE(nn.Module):
    """Wrap an already configured research VAE. Pass cached embeddings for streaming."""

    def __init__(self, vae, embedder=None):
        super().__init__()
        if vae.sample_rate != 16000:
            raise ValueError("SpeakerEmbedder expects a 16 kHz audio model")
        self.vae = vae
        self.embedder = SpeakerEmbedder() if embedder is None else embedder
        self.affine = nn.ModuleList(
            nn.Linear(self.embedder.embedding_dim, 2 * b.out_channels)
            for b in vae.decoder.up_blocks
        )
        for layer in self.affine:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        check_audio_budget(self)
        device = next(vae.parameters()).device
        self.embedder.to(device)
        self.affine.to(device)

    def decode(self, latent, speaker, target_length=None, state=None):
        if speaker.shape != (latent.size(0), self.embedder.embedding_dim):
            raise ValueError("expected one speaker embedding per latent sequence")
        self.vae._validate_target_length(target_length)
        decoder = self.vae.decoder
        if latent.size(-1) == 0:
            return self.vae.decode(latent, target_length, state)
        x = decoder.latent_norm(decoder.latent_proj(latent.transpose(1, 2))).transpose(1, 2)
        for i, (block, affine) in enumerate(zip(decoder.up_blocks, self.affine)):
            stream = None if state is None else state.upsample[i]
            x = block.norm(block.up(x, state=None if stream is None else stream.up))
            scale, bias = affine(speaker).unsqueeze(-1).chunk(2, dim=1)
            x = x * (1 + scale) + bias
            x = block.dropout(block.act(x) if block.act is not None else x)
            for j, residual in enumerate(block.res_blocks):
                x = residual(x, state=None if stream is None else stream.res[j])
        x = decoder.final_conv(x, state=None if state is None else state.final)
        return x[..., :target_length] * self.vae.output_gain

    def forward(self, audio, speaker):
        return self.decode(self.vae.encode(audio), speaker, audio.size(-1))

    def forward_chunk(self, audio, speaker, state):
        latent = self.vae.encode_chunk(audio, state.encoder)
        return self.decode(latent, speaker, state=state.decoder)

