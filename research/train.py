"""Directly train the research CausalAudioVAE with a plain PyTorch loop.

This script deliberately bypasses ``codon.pipeline`` and calls
``research.model.CausalAudioVAE.forward`` directly:

    audio [B, 1, T] -> CausalAudioVAE -> reconstruction [B, 1, T] -> L1/MSE loss

Supported features:
  * directory / tar(.gz) datasets via ``codon.data.audio.AudioDataset``;
  * fixed-duration waveform clips with optional random cropping;
  * AdamW + linear warmup + cosine decay;
  * gradient accumulation, gradient clipping, optional CUDA AMP (bf16/fp16);
  * resumable checkpoints (model/optimizer/scheduler/scaler/RNG/step);
  * ``--init-from`` to initialize weights from any compatible checkpoint
    (including checkpoints produced by the audio pipeline).

Examples (run from the repository root):

    python research/train.py
    python research/train.py --data D:/Datasets/Wenet_Sub --max-steps 1000 \
        --batch-size 4 --grad-accum 4 --output-dir research/checkpoints/direct
    python research/train.py --resume research/checkpoints/direct/last.pt
    python research/train.py --init-from research/checkpoints/wenet_causal_audio_vae/last.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codon.data.audio import AudioDataset, AudioToWaveform, collate_audio_items
from research.repa import WenetPairs, add_repa_options, setup_teacher, training_losses
from research.losses import add_audio_options, configure_audio, spectral_loss, stage_scale, check_audio_budget
from research.model import CausalAudioVAE, align_reconstruction
from codon.block.vae import audio_vae_configs
from research.params import WIDE_DECODER_CONFIG


CHECKPOINT_FORMAT = "research_causal_audio_vae_direct_v1"
_STEP_RE = re.compile(r"^step_(\d+)\.pt$")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return device


def parse_json_mapping(text: Optional[str], name: str, base: Mapping[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    if text is None:
        return result
    try:
        override = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--{name}-config is not valid JSON: {exc}") from exc
    if not isinstance(override, dict):
        raise SystemExit(f"--{name}-config must be a JSON object")
    result.update(override)
    return result


def resolve_audio_configs(args):
    size = getattr(args, "model_size", "42m")
    enc, dec = audio_vae_configs(size)
    if args.decoder_size == "wide":
        if size != "42m":
            raise ValueError("--decoder-size wide applies only to the legacy 42m model")
        dec = WIDE_DECODER_CONFIG
    return (parse_json_mapping(args.encoder_config, "encoder", enc),
            parse_json_mapping(args.decoder_config, "decoder", dec))


def make_lr_lambda(warmup_steps: int, max_steps: int, min_lr_ratio: float):
    warmup = max(0, min(int(warmup_steps), int(max_steps)))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if max_steps <= warmup:
            return 1.0
        progress = (step - warmup) / float(max_steps - warmup)
        progress = max(0.0, min(1.0, progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def extract_audio(batch: Any, device: torch.device) -> torch.Tensor:
    if hasattr(batch, "audio"):
        audio = batch.audio
    elif isinstance(batch, Mapping):
        audio = batch.get("audio", batch.get("waveform"))
    elif isinstance(batch, (tuple, list)):
        audio = batch[0]
    else:
        audio = batch
    if not torch.is_tensor(audio):
        raise TypeError(f"batch audio must be a tensor, got {type(audio).__name__}")
    if audio.ndim == 2:
        audio = audio.unsqueeze(1)
    if audio.ndim != 3:
        raise ValueError(f"expected waveform [B, C, T], got shape {tuple(audio.shape)}")
    return audio.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))


def extract_model_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    """Load model weights from a direct or pipeline checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state: Optional[Mapping[str, Any]] = None
    if isinstance(checkpoint, Mapping):
        for key in ("model", "model_state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                state = value
                break
        if state is None and isinstance(checkpoint.get("payload"), Mapping):
            payload = checkpoint["payload"]
            for key in ("model", "model_state_dict"):
                value = payload.get(key)
                if isinstance(value, Mapping):
                    state = value
                    break
        if state is None and checkpoint and all(
            isinstance(value, torch.Tensor) for value in checkpoint.values()
        ):
            state = checkpoint
    if state is None:
        raise SystemExit(f"could not find model weights in checkpoint: {path}")
    cleaned: Dict[str, torch.Tensor] = {}
    for name, value in state.items():
        for prefix in ("module.", "_orig_mod."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        cleaned[name] = value
    return cleaned


def write_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def prune_step_checkpoints(directory: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    entries = []
    for item in directory.iterdir():
        match = _STEP_RE.match(item.name)
        if match and item.is_file():
            entries.append((int(match.group(1)), item))
    entries.sort(key=lambda pair: pair[0])
    for _, path in entries[:-keep_last]:
        try:
            path.unlink()
        except OSError:
            pass


class CyclicLoader:
    """Iterate a map-style DataLoader forever, recording completed epochs."""

    def __init__(self, loader: DataLoader) -> None:
        self.loader = loader
        self._iterator = None
        self.epoch = 0

    def next_batch(self) -> Any:
        while True:
            if self._iterator is None:
                self._iterator = iter(self.loader)
                self.epoch += 1
            try:
                return next(self._iterator)
            except StopIteration:
                self._iterator = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Directly train research.model.CausalAudioVAE without codon.pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        default=r"D:\Datasets\Wenet_Sub",
        help="audio directory, tar(.gz) archive, or dataset root with archives/manifest",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=str(ROOT / "research" / "checkpoints" / "direct"),
        help="checkpoint output directory",
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--duration", type=float, default=1.0, help="training clip duration in seconds")
    parser.add_argument(
        "--random-crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="randomly crop long clips instead of taking the beginning",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="micro-batch size per forward pass")
    parser.add_argument("--grad-accum", type=int, default=4, help="gradient accumulation steps")
    parser.add_argument("--max-steps", type=int, default=1000, help="total optimizer steps")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--decoder-size", choices=("base", "wide"), default="base")
    add_audio_options(parser)
    add_repa_options(parser)
    parser.add_argument("--recon-loss", choices=("l1", "l2", "mse"), default="l1")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=250, help="periodic checkpoint interval; 0 disables")
    parser.add_argument("--keep-last", type=int, default=3, help="number of periodic step checkpoints to keep")
    parser.add_argument("--resume", default=None, help="resume from a checkpoint written by this script")
    parser.add_argument(
        "--init-from",
        default=None,
        help="initialize model weights from a direct or pipeline checkpoint (optimizer starts fresh)",
    )
    parser.add_argument(
        "--encoder-config",
        default=None,
        help="JSON object overriding parts of research.params.DEFAULT_ENCODER_CONFIG",
    )
    parser.add_argument(
        "--decoder-config",
        default=None,
        help="JSON object overriding parts of research.params.DEFAULT_DECODER_CONFIG",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.batch_size <= 0 or args.grad_accum <= 0 or args.max_steps <= 0:
        raise SystemExit("--batch-size, --grad-accum and --max-steps must be positive")
    if args.duration <= 0 or args.sample_rate <= 0:
        raise SystemExit("--duration and --sample-rate must be positive")
    if args.save_every < 0:
        raise SystemExit("--save-every must be >= 0")
    if args.resume and args.init_from:
        raise SystemExit("use either --resume or --init-from, not both")
    if args.log_every <= 0:
        raise SystemExit("--log-every must be positive")

    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    seed_everything(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if args.amp and not amp_enabled:
        print("warning: AMP requested but CUDA is not available; disabled", flush=True)
    use_fp16 = amp_enabled and args.amp_dtype == "fp16"
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    encoder_config, decoder_config = resolve_audio_configs(args)
    model = CausalAudioVAE(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        sample_rate=args.sample_rate,
    )
    configure_audio(model, args)
    check_audio_budget(model)
    teacher = setup_teacher(model, args, device)
    check_audio_budget(model)
    counts = getattr(model, "parameter_counts", lambda: None)()
    if counts is None:
        counts = {
            "encoder": sum(p.numel() for p in model.encoder.parameters()),
            "decoder": sum(p.numel() for p in model.decoder.parameters()),
            "total": sum(p.numel() for p in model.parameters()),
        }
    print(
        f"model: CausalAudioVAE encoder={int(counts['encoder']):,} "
        f"decoder={int(counts['decoder']):,} total={int(counts['total']):,} "
        f"latent_dim={model.latent_dim} hop_length={model.hop_length}",
        flush=True,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(args.warmup_steps, args.max_steps, args.min_lr_ratio)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if use_fp16 else None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_path = output_dir / "last.pt"
    final_path = output_dir / "final.pt"

    start_step = 0
    start_epoch = 0
    last_loss: Optional[float] = None
    resume_rng: Optional[tuple[Any, Any]] = None
    if args.init_from:
        init_path = Path(args.init_from)
        state = extract_model_state_dict(init_path)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise SystemExit(
                f"failed to load model weights from {init_path}: {exc}"
            ) from exc
        print(f"initialized model weights from {init_path}", flush=True)
    if args.resume:
        resume_path = Path(args.resume)
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping) or checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise SystemExit(
                "--resume expects a checkpoint written by research/train.py; "
                "use --init-from to initialize weights from another checkpoint"
            )
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint.get("step", 0))
        start_epoch = int(checkpoint.get("epoch", 0))
        if checkpoint.get("loss") is not None:
            last_loss = float(checkpoint["loss"])
        resume_rng = (checkpoint.get("torch_rng_state"), checkpoint.get("cuda_rng_state"))
        print(
            f"resumed from {resume_path} at step {start_step} (epoch {start_epoch})",
            flush=True,
        )
        if teacher is not None and checkpoint.get("repa_state"):
            teacher.load_state_dict(checkpoint["repa_state"])
        del checkpoint

    if start_step >= args.max_steps:
        print(
            f"start step {start_step} >= max_steps {args.max_steps}; nothing to train",
            flush=True,
        )
        return 0

    print(f"device={device} amp={'on (' + args.amp_dtype + ')' if amp_enabled else 'off'} seed={args.seed}", flush=True)
    print(f"loading dataset from {args.data} ...", flush=True)
    prepare_start = time.perf_counter()
    transforms = AudioToWaveform(
        sample_rate=args.sample_rate,
        duration=args.duration,
        mono=True,
        random_crop=bool(args.random_crop),
    )
    dataset = WenetPairs(args) if teacher is not None else AudioDataset(
        args.data,
        transforms=transforms,
        sample_rate=args.sample_rate,
        mono=True,
    )
    if teacher is not None and not teacher.bank:
        teacher.calibrate(dataset)
    prepare_elapsed = time.perf_counter() - prepare_start
    dataset_len = len(dataset) if hasattr(dataset, "__len__") else None
    loader_kwargs: Dict[str, Any] = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "collate_fn": collate_audio_items,
        "pin_memory": device.type == "cuda",
        "drop_last": True,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        loader_kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(dataset, generator=generator, **loader_kwargs)
    if len(loader) == 0:
        raise SystemExit(
            f"dataset has fewer than batch_size={args.batch_size} samples; "
            "lower --batch-size or use more data"
        )
    if resume_rng is not None:
        torch_state, cuda_state = resume_rng
        if torch_state is not None:
            torch.set_rng_state(torch_state)
        if device.type == "cuda" and cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
    print(
        f"dataset: {type(dataset).__name__} samples={dataset_len} "
        f"batches/epoch={len(loader)} prepare={prepare_elapsed:.1f}s",
        flush=True,
    )
    print(
        f"training: steps={start_step}->{args.max_steps} "
        f"micro_batch={args.batch_size} grad_accum={args.grad_accum} "
        f"effective_batch={args.batch_size * args.grad_accum} output={output_dir}",
        flush=True,
    )

    criterion = (
        (lambda recon, target: F.l1_loss(recon, target))
        if args.recon_loss == "l1"
        else (lambda recon, target: F.mse_loss(recon, target))
    )
    cyclic = CyclicLoader(loader)
    cyclic.epoch = start_epoch
    step = start_step
    session_start = time.perf_counter()
    session_samples = 0
    window_loss = 0.0
    window_count = 0
    model.train()

    def save_now(path: Path) -> None:
        payload = {
            "format": CHECKPOINT_FORMAT,
            "step": int(step),
            "epoch": int(cyclic.epoch),
            "loss": float(last_loss) if last_loss is not None else None,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state(device)
                if device.type == "cuda" and torch.cuda.is_available()
                else None
            ),
            "args": vars(args),
            "repa_state": teacher.state_dict() if teacher else None,
            "model_config": {
                "encoder": encoder_config,
                "decoder": decoder_config,
            },
        }
        write_checkpoint(path, payload)

    try:
        while step < args.max_steps:
            optimizer.zero_grad(set_to_none=True)
            micro_losses = []
            scale = stage_scale(args, step)
            model.latent_noise = scale * args.latent_noise
            for _ in range(args.grad_accum):
                batch = cyclic.next_batch()
                audio = extract_audio(batch, device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    latent = model.encode(audio)
                    reconstruction = model.decode(latent, target_length=audio.size(-1))
                    if reconstruction.shape != audio.shape:
                        raise RuntimeError(
                            f"reconstruction shape {tuple(reconstruction.shape)} "
                            f"does not match input {tuple(audio.shape)}"
                        )
                    aligned_reconstruction, aligned_audio = align_reconstruction(
                        reconstruction, audio, model.hop_length
                    )
                    loss = criterion(aligned_reconstruction, aligned_audio)
                    if args.spectral_weight:
                        loss = loss + args.spectral_weight * spectral_loss(aligned_reconstruction, aligned_audio)
                    extra = training_losses(model, teacher, latent,
                                            batch["text"] if teacher else None, args, scale)
                    loss = loss + sum(extra.values())
                scaled_loss = loss / float(args.grad_accum)
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                micro_losses.append(float(loss.detach().float().item()))
            if scaler is not None:
                scaler.unscale_(optimizer)
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            step += 1
            session_samples += int(audio.shape[0]) * args.grad_accum
            step_loss = sum(micro_losses) / float(len(micro_losses))
            last_loss = step_loss
            window_loss += step_loss
            window_count += 1

            if step == start_step + 1 or step % args.log_every == 0 or step == args.max_steps:
                elapsed = time.perf_counter() - session_start
                samples_per_sec = session_samples / max(elapsed, 1e-6)
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"step {step:6d}/{args.max_steps} | loss {window_loss / window_count:.6f} "
                    f"| lr {lr_now:.3e} | {samples_per_sec:.1f} samples/s "
                    f"| elapsed {elapsed:.0f}s"
                    + "".join(f" | {k} {v.item():.5f}" for k, v in extra.items()),
                    flush=True,
                )
                window_loss = 0.0
                window_count = 0

            if args.save_every > 0 and step % args.save_every == 0:
                save_now(last_path)
                step_path = output_dir / f"step_{step:07d}.pt"
                if not step_path.exists():
                    shutil.copyfile(last_path, step_path)
                prune_step_checkpoints(output_dir, args.keep_last)
                print(f"saved checkpoint: {last_path} (also {step_path.name})", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted; saving checkpoint ...", flush=True)
        interrupted_path = output_dir / "interrupted.pt"
        save_now(interrupted_path)
        shutil.copyfile(interrupted_path, last_path)
        print(f"saved interrupted checkpoint: {interrupted_path}", flush=True)
        return 130

    save_now(final_path)
    shutil.copyfile(final_path, last_path)
    total_elapsed = time.perf_counter() - session_start
    print(
        f"training finished at step {step}/{args.max_steps}: "
        f"last_loss={last_loss if last_loss is not None else float('nan'):.6f} "
        f"session_time={total_elapsed:.1f}s",
        flush=True,
    )
    print(f"checkpoints: {final_path} and {last_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
