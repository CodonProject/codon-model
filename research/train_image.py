"""Train TinyImageVAE on local Hugging Face image Parquet shards."""
import argparse
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codon.model.types.autoencoder import AutoencoderOutput
from codon.pipeline.callback import Callback
from codon.pipeline.image import ImageAutoencoderConfig, ImageAutoencoderPipeline
from research.image_vae import TinyImageVAE
from research.checkpoint_io import write_checkpoint


def transform(raw, size, rng=None):
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    side = min(width, height)
    if rng is None:
        left, top = (width - side) // 2, (height - side) // 2
    else:
        side = max(1, int(side * rng.uniform(0.8, 1.0)))
        left, top = rng.randint(0, width - side), rng.randint(0, height - side)
        if rng.random() < 0.5:
            image = ImageOps.mirror(image)
    image = image.crop((left, top, left + side, top + side))
    image = image.resize((size, size), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(127.5).sub_(1)


class ImageSplit:
    """Shuffle indices in blocks of eight row groups, keeping only compressed bytes cached."""

    def __init__(self, root, split, size):
        paths = sorted((root / "data").glob(f"{split}-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No {split} Parquet files under {root / 'data'}")
        self.files = [pq.ParquetFile(p) for p in paths]
        self.groups = [(i, j, f.metadata.row_group(j).num_rows)
                       for i, f in enumerate(self.files) for j in range(f.num_row_groups)]
        self.count = sum(g[2] for g in self.groups)
        self.size = size

    def read(self, group):
        i, j, _ = group
        column = self.files[i].read_row_group(j, columns=["image"]).column(0)
        return [row["bytes"] for row in column.to_pylist()]

    def fixed(self, count):
        if not 1 <= count <= self.count:
            raise ValueError("invalid validation sample count")
        # Even spacing across label-ordered records.
        selected = [int((i + 0.5) * self.count / count) for i in range(count)]
        images = []
        offset = 0
        for group in self.groups:
            indices = [i-offset for i in selected if offset <= i < offset+group[2]]
            if indices:
                rows = self.read(group)
                images.extend(transform(rows[i], self.size) for i in indices)
            offset += group[2]
        return torch.stack(images)

    def stream(self, seed, consumed=0):
        epoch, skip = divmod(consumed, self.count)
        while True:
            rng = random.Random(seed + epoch)
            groups = self.groups.copy()
            rng.shuffle(groups)
            for pos in range(0, len(groups), 8):
                block = groups[pos:pos+8]
                order = [(j, k) for j, group in enumerate(block) for k in range(group[2])]
                rng.shuffle(order)
                if skip >= len(order):
                    skip -= len(order)
                    continue
                cache = [self.read(group) for group in block]
                for index, (j, k) in enumerate(order[skip:], start=skip):
                    crop_rng = random.Random(f"{seed}/{epoch}/{pos}/{index}")
                    yield transform(cache[j][k], self.size, crop_rng)
                skip = 0
            epoch += 1


def reconstruction_terms(prediction, target):
    x = prediction.float()
    pixel = F.l1_loss(x, target)
    edges = sum(F.l1_loss(x.diff(dim=d), target.diff(dim=d)) for d in (-1, -2)) / 2
    coarse = F.l1_loss(F.avg_pool2d(x, 4), F.avg_pool2d(target, 4))
    return pixel + 0.25 * edges + 0.25 * coarse, pixel


def image_loss(prediction, target, posterior, beta):
    recon, pixel = reconstruction_terms(prediction, target)
    kl = posterior.kl()
    return recon + beta * kl, pixel, kl


@torch.no_grad()
def validate(model, images, device, batch_size, path):
    model.eval()
    recon = torch.cat([model(batch.to(device), sample=False).reconstruction.cpu()
                       for batch in images.split(batch_size)])
    mse = (recon - images).square().mean((1, 2, 3)).clamp_min(1e-12)
    psnr = (10 * torch.log10(4 / mse)).mean().item()
    # Put each reference next to its deterministic reconstruction.
    rows = torch.cat([images[:4], recon[:4]], dim=-1)
    grid = torch.cat(list(rows), dim=1).permute(1, 2, 0)
    Image.fromarray(((grid + 1) * 127.5).round().clamp(0, 255).byte().numpy()).save(path)
    model.train()
    return psnr


class PipelineImageVAE(TinyImageVAE):
    """Keep TinyImageVAE's state dict layout and expose the Codon output contract."""

    def forward(self, x, sample=None):
        reconstruction, posterior = super().forward(x, sample=sample)
        return AutoencoderOutput(reconstruction=reconstruction.float(), losses={"kl": posterior.kl()})


class TinyImagePipeline(ImageAutoencoderPipeline):
    def __init__(self, config, model, args, callbacks=None):
        super().__init__(config, model=model, callbacks=callbacks)
        self.args = args
        self.consumed = 0

    def _reconstruction_loss(self, reconstruction, images):
        return reconstruction_terms(reconstruction, images)[0]

    def train_step(self, batch):
        beta = self.args.kl_weight * min(1., (self.state.global_step + 1) / max(1, self.args.kl_warmup))
        self.config.quant_weight = beta
        metrics = super().train_step(batch)
        self.consumed += len(batch)
        metrics["loss/kl"] = metrics.pop("loss/quant")
        metrics["kl_weight"] = beta
        return metrics

    def _extra_state_payload(self):
        extra = super()._extra_state_payload()
        extra.update(
            consumed=self.consumed, rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            image_args={k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()},
        )
        return extra

    def _load_extra_payload(self, payload):
        super()._load_extra_payload(payload)
        for key in ("size", "seed", "eval_size", "data", "ema"):
            if str(getattr(self.args, key)) != str(payload["image_args"][key]):
                raise ValueError(f"resume requires matching --{key.replace('_', '-')}")
        self.consumed = payload["consumed"]
        torch.set_rng_state(payload["rng"].cpu())
        if self.device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), self.device)
        if self._ema is not None:
            self._ema._capture = self.state.global_step


class ImageMonitor(Callback):
    def __init__(self, args, images):
        self.args = args
        self.images = images

    def on_step_end(self, pipeline, step_metrics):
        step = pipeline.state.global_step
        args = self.args
        if step == 1 or step % args.log_every == 0 or step == args.stop_at:
            m = step_metrics
            print(f"step={step} loss={m['loss/train']:.5f} recon={m['loss/recon']:.5f} "
                  f"kl={m['loss/kl']:.4f} beta={m['kl_weight']:.2e} lr={m['lr']:.2e}", flush=True)
        if step % args.eval_every and step != args.stop_at:
            return
        out = args.output
        with pipeline._ema_context(args.ema):
            score = validate(pipeline.model, self.images, pipeline.device, args.batch_size,
                             out / f"step_{step:07d}.png")
            if score > pipeline.state.best_metric:
                pipeline.state.best_metric = score
                pipeline.state.best_metric_name = "psnr/eval"
                write_checkpoint(out / "best.pt", dict(model=pipeline.model.state_dict(), step=step, psnr=score))
        print(f"validation step={step} PSNR={score:.3f} dB", flush=True)
        pipeline.log({"psnr/eval": score})
        with (out / "validation.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(step=step, psnr=score)) + "\n")
        pipeline.save_checkpoint(str(out / "last.pt"))

    def on_interrupt(self, pipeline):
        pipeline.save_checkpoint(str(self.args.output / "interrupted.pt"))


def batches(split, seed, consumed, batch_size, steps):
    stream = split.stream(seed, consumed)
    for _ in range(steps):
        yield torch.stack([next(stream) for _ in range(batch_size)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(r"D:\Datasets\mini_image"))
    p.add_argument("--output", type=Path, default=Path("research/checkpoints/image"))
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--stop-at", type=int, help="Stop and save at this absolute step without shortening the LR schedule")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--kl-weight", type=float, default=1e-4)
    p.add_argument("--kl-warmup", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-size", type=int, default=32)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ema", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Resume a Codon pipeline checkpoint")
    mode.add_argument("--init-from", type=Path, help="Initialize from best.pt or a legacy raw checkpoint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.stop_at is None:
        args.stop_at = args.steps
    if not 1 <= args.stop_at <= args.steps:
        p.error("--stop-at must lie between 1 and --steps")
    if min(args.steps, args.batch_size, args.grad_accum, args.eval_every, args.eval_size,
           args.log_every, args.lr) <= 0 or args.size < 16 or min(args.kl_weight, args.warmup, args.kl_warmup) < 0:
        p.error("invalid size, learning rate, weight or training interval")
    device = torch.device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    train = ImageSplit(args.data, "train", args.size)
    valid = ImageSplit(args.data, "validation", args.size).fixed(args.eval_size)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((out / name).exists() for name in ("last.pt", "best.pt", "interrupted.pt")):
        p.error("output already contains checkpoints; choose --resume or a new --output")
    effective = args.batch_size * args.grad_accum
    config = ImageAutoencoderConfig(
        image_size=args.size, value_range="-11", learning_rate=args.lr,
        warmup_steps=args.warmup, weight_decay=0.01, max_steps=args.steps,
        batch_size=effective, grad_accum_steps=args.grad_accum, use_ema=args.ema,
        eval_use_ema=args.ema, adv_weight=0., perceptual_weight=0., device=str(device),
        use_progress=args.progress, save_every_steps=0, ckpt_dir=str(out), seed=None,
    )
    model = PipelineImageVAE()
    if args.init_from:
        weights = torch.load(args.init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(weights["model"])
        del weights
    pipeline = TinyImagePipeline(config, model, args, callbacks=[ImageMonitor(args, valid)])
    pipeline.setup()
    if args.resume:
        pipeline.load_checkpoint(str(args.resume))
        pipeline.state.interrupted = False
    remaining = args.stop_at - pipeline.state.global_step
    print(f"{pipeline.name} train={train.count} validation={len(valid)} device={device} "
          f"bf16={amp} effective_batch={effective} start={pipeline.state.global_step}", flush=True)
    if remaining <= 0:
        return
    data = batches(train, args.seed, pipeline.consumed, effective, remaining)
    pipeline.train(data, num_epochs=pipeline.state.epoch + 1, steps_per_epoch=remaining, use_amp=amp)


if __name__ == "__main__":
    main()
