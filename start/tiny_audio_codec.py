"""16 kHz streaming audio codec using Codon's causal VAE contract."""
from pathlib import Path

import torch

from codon.block.vae import CausalAudioVAE, audio_vae_configs
from codon.pipeline.base import PipelinePhase


def read_pipeline_checkpoint(path):
    """Map checkpoint tensors lazily, including the large optimizer state."""
    with torch.serialization.safe_globals([PipelinePhase]):
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    if "payload" not in checkpoint:
        raise ValueError("Expected a Codon audio pipeline checkpoint")
    return checkpoint


class TinyAudioCodec(CausalAudioVAE):
    """Continuous 50 Hz codec. Use encode(audio).latent or encode_chunk(audio, state)."""

    def __init__(self, size="128m", *, sample_rate=16000, upsample="hybrid",
                 sphere=True, output_gain=0.05, latent_noise=0., encoder_config=None,
                 decoder_config=None):
        enc, dec = audio_vae_configs(size)
        enc.update(encoder_config or {})
        dec.update(decoder_config or {})
        super().__init__(encoder_config=enc, decoder_config=dec, sample_rate=sample_rate,
                         upsample=upsample, sphere=sphere, output_gain=output_gain,
                         latent_noise=latent_noise)
        self.codec_config = dict(size=size, sample_rate=sample_rate, upsample=upsample,
                                 sphere=sphere, output_gain=output_gain, latent_noise=latent_noise,
                                 encoder_config=enc, decoder_config=dec)

    @classmethod
    def from_checkpoint(cls, path, device="cpu", *, use_ema=True):
        """Load inference weights without the training-only language projection."""
        payload = read_pipeline_checkpoint(path)["payload"]
        config = payload.get("codec_config")
        if config is None:
            # Earlier research pipeline snapshots store CLI arguments only.
            from argparse import Namespace
            from research.audio.config import resolve_audio_configs
            args = Namespace(**payload["research_args"])
            enc, dec = resolve_audio_configs(args)
            config = dict(size=getattr(args, "model_size", "42m"), sample_rate=args.sample_rate,
                          upsample=args.upsample, sphere=args.sphere, output_gain=args.output_gain,
                          encoder_config=enc, decoder_config=dec)
        weights = payload.get("ema") if use_ema else None
        if weights is None:
            weights = payload["model"]
        model = cls(**config)
        model.load_state_dict({k: v for k, v in weights.items() if not k.startswith("repa_head.")})
        return model.to(device).eval()
