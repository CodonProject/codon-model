"""Small Wenet speaker-conditioning experiment. Run with python -m research.train_speaker."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from codon.data.audio import load_audio
from research.audio.speaker_data import batch as _batch, load_backbone, shard_files
from research.audio.speaker_data import crop_pair as crop_pair
from research.checkpoint_io import write_checkpoint

from .losses import spectral_loss
from .model import align_reconstruction
from .speaker import SpeakerAudioVAE


def batch(files, size, rng, device):
    """Keep the training entry point's audio loader replaceable by callers."""
    return _batch(files, size, rng, device, loader=load_audio)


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
