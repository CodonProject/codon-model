"""Load frozen backbones and paired speech samples."""

import argparse

import torch

from codon.data.audio import load_audio
from codon.pipeline.base import PipelinePhase
from research.audio.config import resolve_audio_configs
from research.losses import configure_audio
from research.model import CausalAudioVAE


def load_backbone(path, device, key="ema"):
    with torch.serialization.safe_globals([PipelinePhase]):
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    payload = saved["payload"]
    args = argparse.Namespace(**payload["research_args"])
    enc, dec = resolve_audio_configs(args)
    vae = CausalAudioVAE(
        encoder_config=enc, decoder_config=dec, sample_rate=args.sample_rate
    )
    configure_audio(vae, args)
    weights = {k: v for k, v in payload[key].items() if not k.startswith("repa_head.")}
    vae.load_state_dict(weights, strict=True)
    return vae.requires_grad_(False).eval().to(device), saved["state"]["global_step"]


def shard_files(root, shard):
    name = f"WenetSpeech4TTS_Premium_{shard}"
    dirs = list(
        (root / ".codon_cache/archives").glob(name + ".tar.gz-*/" + name + "/wavs")
    )
    if len(dirs) != 1 or not (dirs[0].parents[1] / ".complete").is_file():
        raise ValueError(f"Expected one complete audio cache for {name}")
    return sorted(dirs[0].glob("*.wav"))


def crop_pair(wave, rng):
    """Disjoint 2s reference and 1s target with a 100 ms gap, in random order."""
    if wave.size(-1) < 49600:
        return None
    start = rng.randrange(wave.size(-1) - 49600 + 1)
    clip = wave[..., start : start + 49600]
    if rng.random() < 0.5:
        ref, target = clip[..., :32000], clip[..., -16000:]
    else:
        ref, target = clip[..., -32000:], clip[..., :16000]
    if min(ref.square().mean(), target.square().mean()) < 1e-5:
        return None
    return ref, target


def batch(files, size, rng, device, *, loader=load_audio):
    pairs = []
    for path in rng.sample(files, min(len(files), size * 10)):
        pair = crop_pair(loader(path, sample_rate=16000), rng)
        if pair is not None:
            pairs.append(pair)
        if len(pairs) == size:
            return tuple(torch.stack(group).to(device) for group in zip(*pairs))
    raise ValueError("Insufficient non-silent clips at least 3.1 seconds long")
