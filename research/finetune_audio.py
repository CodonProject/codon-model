"""Reconstruction-only adaptation of the hybrid audio VAE on Wenet."""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codon.data.audio import load_audio
from codon.pipeline.base import PipelinePhase
from research.losses import check_audio_budget, spectral_loss
from research.model import align_reconstruction
from research.checkpoint_io import write_checkpoint
from research.audio.speaker_data import batch, load_backbone, shard_files
from research.audio.samples import _write_wav


def objective(y, x, spectral_weight=0.85):
    # Normalize per utterance to avoid letting the loudest clips dominate.
    rms = x.square().mean(-1).sqrt().clamp_min(0.015)
    error = y.float() - x
    relative = (error.square().mean(-1) + 1e-9).sqrt() / rms
    return relative.mean() + spectral_weight * spectral_loss(y, x) + F.l1_loss(y.float(), x)


def sample_audio(files, rng, size, device):
    clips = []
    for f in rng.sample(files, min(len(files), size * 10)):
        wav = load_audio(f, sample_rate=16000)
        if wav.size(-1) < 16000:
            continue
        start = rng.randrange(wav.size(-1) - 16000 + 1)
        clip = wav[:, start:start + 16000]
        if clip.square().mean() > 1e-5:
            clips.append(clip)
        if len(clips) == size:
            return torch.stack(clips).to(device)
    raise RuntimeError("Insufficient usable speech")


@torch.no_grad()
def evaluate(model, clips, output=None):
    model.eval()
    ys = torch.cat([model(x) for x in clips.split(2)])
    y, x = align_reconstruction(ys, clips, model.hop_length)
    snr = 10 * torch.log10(x.square().mean((1, 2)) / (x-y).square().mean((1, 2)).clamp_min(1e-12))
    if output:
        _write_wav(output, y[:4].transpose(0, 1).flatten(1), 16000)
    metrics = dict(snr_db=snr.mean(), median_db=snr.median(), p10_db=snr.quantile(0.1),
                   corr=F.cosine_similarity(x.flatten(1), y.flatten(1)).mean(),
                   spectral=spectral_loss(y, x), mae=F.l1_loss(y, x))
    return {key: float(value) for key, value in metrics.items()}, snr.cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(r"D:\Datasets\Wenet_Sub"))
    p.add_argument("--source", type=Path, default=Path("research/checkpoints/speaker_pilot/hybrid_step_24750.pt"))
    p.add_argument("--output", type=Path, default=Path("research/checkpoints/audio_refined"))
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--spectral-weight", type=float, default=0.85)
    p.add_argument("--lr", type=float, default=4e-6)
    args = p.parse_args()
    if args.spectral_weight < 0 or min(args.steps, args.batch_size, args.eval_every, args.lr) <= 0:
        p.error("steps, batch size, evaluation interval and learning rate must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    rng = random.Random(42)
    model, start = load_backbone(args.source, device)
    check_audio_budget(model)
    model.latent_noise = 0.
    with torch.serialization.safe_globals([PipelinePhase]):
        config = torch.load(args.source, weights_only=True, mmap=True, map_location="cpu")["payload"]["research_args"]
    config.update(spectral_weight=args.spectral_weight, latent_noise=0., repa_weight=0., contrast_weight=0., variance_weight=0.)
    train = [p for i in (0, 1, 2) for p in shard_files(args.data, i)]
    held = shard_files(args.data, 3)
    # Reproduce the fixed 128-pair speaker benchmark; exclude every candidate from validation.
    test = batch(held, 128, random.Random(1234), device)[1]
    excluded = set(random.Random(1234).sample(held, 1280))
    valid = sample_audio([f for f in held if f not in excluded], random.Random(53), 48, device)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    _write_wav(out/"original.wav", test[:4, :, :-model.hop_length].transpose(0, 1).flatten(1), 16000)
    ema = copy.deepcopy(model).eval()
    model.requires_grad_(True).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * .2)
    baseline, _ = evaluate(ema, valid)
    best = baseline["snr_db"]
    best_score = float("-inf")
    best_step = 0
    print("validation baseline", baseline, flush=True)
    report = {"source_step": start, "spectral_weight": args.spectral_weight, "validation": {0: baseline}}
    for step in range(1, args.steps + 1):
        audio = sample_audio(train, rng, args.batch_size, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            y, x = align_reconstruction(model(audio), audio, model.hop_length)
            loss = objective(y, x, args.spectral_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.025)
        if step % args.eval_every == 0 or step == args.steps:
            metrics, _ = evaluate(ema, valid)
            report["validation"][step] = metrics
            print(step, metrics, flush=True)
            score = metrics["snr_db"] - 15 * metrics["spectral"]
            if score > best_score:
                best_score = score
                write_checkpoint(out/"candidate.pt", {
                    "state": {"global_step": start + step},
                    "payload": {"ema": ema.state_dict(), "research_args": config},
                    "source_step": start,
                })
            if metrics["snr_db"] > best and metrics["spectral"] <= baseline["spectral"]:
                best = metrics["snr_db"]
                best_step = step
                write_checkpoint(out/"best.pt", {
                    "state": {"global_step": start + step},
                    "payload": {"ema": ema.state_dict(), "research_args": config},
                    "source_step": start, "finetune_args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                })
    original, _ = load_backbone(args.source, device)
    chosen, _ = load_backbone(out/"best.pt", device) if best_step else (original, start)
    report["best_step"] = best_step
    report["before"], before = evaluate(original, test, out/"before.wav")
    report["after"], after = evaluate(chosen, test, out/"after.wav")
    report["improved_clips"] = int((after > before).sum())
    report["test_size"] = len(test)
    (out/"metrics.json").write_text(json.dumps(report, indent=2), "utf8")
    print("test", report["before"], report["after"], report["improved_clips"], flush=True)


if __name__ == "__main__":
    main()
