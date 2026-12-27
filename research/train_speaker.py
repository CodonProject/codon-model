"""Small Wenet speaker-conditioning experiment. Run with python -m research.train_speaker."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from codon.data.audio import load_audio
from codon.pipeline.base import PipelinePhase
from .losses import configure_audio, spectral_loss
from .model import CausalAudioVAE, align_reconstruction
from .params import DEFAULT_ENCODER_CONFIG, DEFAULT_DECODER_CONFIG, WIDE_DECODER_CONFIG
from .speaker import SpeakerAudioVAE
from .train import parse_json_mapping, write_checkpoint


def load_backbone(path, device, key="ema"):
    with torch.serialization.safe_globals([PipelinePhase]):
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    payload = saved["payload"]
    args = argparse.Namespace(**payload["research_args"])
    base = WIDE_DECODER_CONFIG if args.decoder_size == "wide" else DEFAULT_DECODER_CONFIG
    vae = CausalAudioVAE(
        encoder_config=parse_json_mapping(args.encoder_config, "encoder", DEFAULT_ENCODER_CONFIG),
        decoder_config=parse_json_mapping(args.decoder_config, "decoder", base),
        sample_rate=args.sample_rate,
    )
    configure_audio(vae, args)
    weights = {k: v for k, v in payload[key].items() if not k.startswith("repa_head.")}
    vae.load_state_dict(weights, strict=True)
    return vae.requires_grad_(False).eval().to(device), saved["state"]["global_step"]


def load_pilot(backbone, adapter, device):
    """Restore a trusted local backbone and its matching speaker-only checkpoint."""
    saved = torch.load(adapter, map_location="cpu", weights_only=True)
    vae, step = load_backbone(backbone, device, saved["weights"])
    if step != saved["backbone_step"]:
        raise ValueError("Backbone step differs from the speaker training checkpoint")
    model = SpeakerAudioVAE(vae)
    model.embedder.load_state_dict(saved["embedder"])
    model.affine.load_state_dict(saved["affine"])
    return model.eval()


def shard_files(root, shard):
    name = f"WenetSpeech4TTS_Premium_{shard}"
    dirs = list((root / ".codon_cache/archives").glob(name + ".tar.gz-*/" + name + "/wavs"))
    if len(dirs) != 1 or not (dirs[0].parents[1] / ".complete").is_file():
        raise ValueError(f"Expected one complete audio cache for {name}")
    return sorted(dirs[0].glob("*.wav"))


def crop_pair(wave, rng):
    """Disjoint 2s reference and 1s target with a 100 ms gap, in random order."""
    if wave.size(-1) < 49600:
        return None
    start = rng.randrange(wave.size(-1) - 49600 + 1)
    clip = wave[..., start:start + 49600]
    if rng.random() < 0.5:
        ref, target = clip[..., :32000], clip[..., -16000:]
    else:
        ref, target = clip[..., -32000:], clip[..., :16000]
    if min(ref.square().mean(), target.square().mean()) < 1e-5:
        return None
    return ref, target


def batch(files, size, rng, device):
    pairs = []
    for path in rng.sample(files, min(len(files), size * 10)):
        pair = crop_pair(load_audio(path, sample_rate=16000), rng)
        if pair is not None:
            pairs.append(pair)
        if len(pairs) == size:
            return tuple(torch.stack(group).to(device) for group in zip(*pairs))
    raise ValueError("Insufficient non-silent clips at least 3.1 seconds long")


def pair_loss(a, b):
    scores = a @ b.T / 0.1
    labels = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2


@torch.no_grad()
def evaluate(model, reference, target):
    model.eval()
    speaker = model.embedder(reference)
    query = model.embedder(target)
    sims = query @ speaker.T
    n = len(sims)
    diag = torch.eye(n, device=sims.device, dtype=torch.bool)
    metrics = dict(pair_top1=(sims.argmax(1) == torch.arange(n, device=sims.device)).float().mean(),
                   pair_gap=sims.diag().mean() - sims[~diag].mean())
    latent = model.vae.encode(target)
    for name, vectors in [("base", None), ("matched", speaker), ("swapped", speaker.roll(1, 0))]:
        outputs = []
        for i, z in enumerate(latent.split(1)):
            outputs.append(model.vae.decode(z) if vectors is None else model.decode(z, vectors[i:i+1]))
        y, x = align_reconstruction(torch.cat(outputs), target, model.vae.hop_length)
        snr = 10 * torch.log10(x.square().mean((1, 2)) / (x-y).square().mean((1, 2)).clamp_min(1e-12))
        metrics[name + "_snr_db"] = snr.mean()
        metrics[name + "_corr"] = F.cosine_similarity(x.flatten(1), y.flatten(1)).mean()
    return {k: round(v.item(), 6) for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(r"D:\Datasets\Wenet_Sub"))
    parser.add_argument("--backbone", type=Path, default=Path("research/checkpoints/hybrid/last.pt"))
    parser.add_argument("--output", type=Path, default=Path("research/checkpoints/speaker_pilot"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.eval_size) < 2 or args.steps < 1:
        parser.error("need positive steps and at least two pairs per batch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train = shard_files(args.data, 2)
    valid = shard_files(args.data, 3)
    held_out = batch(valid, args.eval_size, random.Random(args.seed + 1), device)
    vae, step = load_backbone(args.backbone, device)
    model = SpeakerAudioVAE(vae)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"backbone_step": step, "seed": args.seed, "eval_pairs": args.eval_size,
              "train_shard": 2, "eval_shard": 3, "steps": args.steps}
    report["before"] = evaluate(model, *held_out)
    print(report, flush=True)
    opt = torch.optim.AdamW([{"params": model.embedder.parameters(), "lr": 2e-4},
                             {"params": model.affine.parameters(), "lr": 3e-5}])
    model.embedder.train()
    model.affine.train()
    for i in range(1, args.steps + 1):
        ref, target = batch(train, args.batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        a, b = model.embedder(ref), model.embedder(target)
        contrast = pair_loss(a, b)
        # Bound decoder memory by using one reconstruction per contrastive batch.
        y, x = align_reconstruction(model(target[:1], a[:1]), target[:1], vae.hop_length)
        recon = F.l1_loss(y, x) + 0.03 * spectral_loss(y, x)
        loss = recon + 0.01 * contrast
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if i == 1 or i % 25 == 0:
            print(f"step {i} recon={recon.item():.5f} contrast={contrast.item():.4f}", flush=True)
    report["after"] = evaluate(model, *held_out)
    print(report["after"], flush=True)
    write_checkpoint(args.output / "speaker.pt", {
        "backbone": str(args.backbone.resolve()), "backbone_step": step, "weights": "ema",
        "embedder": model.embedder.state_dict(), "affine": model.affine.state_dict(),
    })
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), "utf8")


if __name__ == "__main__":
    main()

