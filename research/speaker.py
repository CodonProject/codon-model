"""Optional speaker conditioning for the research audio VAE."""
from torch import nn

from codon.block.vae.speaker import SpeakerEmbedder
from .losses import check_audio_budget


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

