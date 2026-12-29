"""Pipeline arguments, validation and training schedule."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

from research.losses import (
    add_audio_options,
)
from research.repa import add_repa_options

ROOT = Path(__file__).resolve().parents[2]

# Epoch count handed to the pipeline when training has neither --epochs nor --max-steps.
UNLIMITED_EPOCHS = 2**31 - 1
# Default horizon for linear warmup + cosine decay when the run has no
# --epochs / --max-steps bound. A short (1000-step) cosine decays lr to
# min_lr_ratio long before the 42M model leaves its initial silence plateau,
# so the unbounded default uses a long horizon and effectively holds lr near
# its maximum during early training. After this horizon lr stays at
# min_lr_ratio * lr.
DEFAULT_SCHEDULE_STEPS = 100_000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train research.model.CausalAudioVAE with AudioAutoencoderPipeline "
            "(AdamW + cosine schedule, EMA, pipeline checkpoints)."
        ),
    )
    parser.add_argument(
        "--data",
        default=r"D:\Datasets\Wenet_Sub",
        help="training audio directory or .tar(.gz) archive",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        "--ckpt-dir",
        default=str(ROOT / "research" / "checkpoints" / "pipeline"),
        help="directory for pipeline checkpoints (last.pt / final.pt / interrupted.pt)",
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument(
        "--duration", type=float, default=1.0, help="training clip duration in seconds"
    )
    parser.add_argument(
        "--random-crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="randomly crop long clips instead of taking their head",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4, help="micro-batch size per forward pass"
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="gradient accumulation steps (effective batch = batch-size * grad-accum)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="total number of passes over the data; None means unlimited",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="optional cap on total optimizer steps; None means no step limit",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="optimizer steps per pass over the data "
        "(default: one full pass = ceil(len(dataset)/(batch_size*grad_accum)))",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--persistent-workers", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=0,
        help="background batch prefetch depth (0 disables the prefetcher thread)",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument(
        "--schedule-steps",
        type=int,
        default=None,
        help="horizon of linear warmup + cosine decay in optimizer steps; default: "
        "--max-steps if given, else --epochs * steps_per_epoch, "
        f"else {DEFAULT_SCHEDULE_STEPS}",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--decoder-size", choices=("base", "wide"), default="base")
    add_audio_options(parser, allow_auto=True)
    add_repa_options(parser)
    parser.add_argument("--recon-loss", choices=("l1", "l2", "mse"), default="l1")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="CUDA bf16 autocast for the forward/backward pass (no-op on CPU)",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="maintain EMA weights and evaluate with them",
    )
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="evaluate (loss/eval, snr/eval on the training clips) every N passes; None disables",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="compile the model forward with torch.compile",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="disable the tqdm progress bar"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="optional metric log interval in steps; 0 (default) disables periodic logs",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=250,
        help="periodic last.pt interval; 0 disables periodic saves "
        "(final/interrupted checkpoints are always written)",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=500,
        help="save original/reconstructed wav and a log-mel comparison png every N steps; "
        "0 disables periodic samples",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="dataset index of the fixed clip used for periodic audio samples",
    )
    parser.add_argument(
        "--resume",
        "--resume-from",
        default=None,
        help="resume from a pipeline checkpoint written by this script or AudioAutoencoderPipeline",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="initialize model weights from any compatible checkpoint (direct or pipeline format)",
    )
    parser.add_argument(
        "--encoder-config",
        default=None,
        help="JSON overrides for the selected encoder preset",
    )
    parser.add_argument(
        "--decoder-config",
        default=None,
        help="JSON overrides for the selected decoder preset",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "--batch-size": args.batch_size,
        "--grad-accum": args.grad_accum,
        "--sample-rate": args.sample_rate,
        "--duration": args.duration,
        "--lr": args.lr,
        "--grad-clip": args.grad_clip,
    }
    for flag, value in positive.items():
        if value <= 0:
            raise SystemExit(f"{flag} must be positive, got {value}")
    if args.max_steps is not None and args.max_steps <= 0:
        raise SystemExit(f"--max-steps must be positive, got {args.max_steps}")
    if args.epochs is not None and args.epochs <= 0:
        raise SystemExit(f"--epochs must be positive, got {args.epochs}")
    non_negative = {
        "--warmup-steps": args.warmup_steps,
        "--num-workers": args.num_workers,
        "--prefetch-batches": args.prefetch_batches,
        "--log-every": args.log_every,
        "--save-every": args.save_every,
        "--sample-every": args.sample_every,
        "--weight-decay": args.weight_decay,
    }
    for flag, value in non_negative.items():
        if value < 0:
            raise SystemExit(f"{flag} must be non-negative, got {value}")
    if args.sample_index < 0:
        raise SystemExit(
            f"--sample-index must be non-negative, got {args.sample_index}"
        )
    if args.steps_per_epoch is not None and args.steps_per_epoch <= 0:
        raise SystemExit(
            f"--steps-per-epoch must be positive, got {args.steps_per_epoch}"
        )
    if args.schedule_steps is not None and args.schedule_steps <= 0:
        raise SystemExit(
            f"--schedule-steps must be positive, got {args.schedule_steps}"
        )
    if args.num_workers > 0 and args.prefetch_factor <= 0:
        raise SystemExit(
            f"--prefetch-factor must be positive, got {args.prefetch_factor}"
        )
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise SystemExit(f"--min-lr-ratio must be in [0, 1], got {args.min_lr_ratio}")
    if not 0.0 < args.ema_decay <= 1.0:
        raise SystemExit(f"--ema-decay must be in (0, 1], got {args.ema_decay}")
    if args.eval_every is not None and args.eval_every <= 0:
        raise SystemExit(
            f"--eval-every must be positive or None, got {args.eval_every}"
        )
    if args.resume and args.init_from:
        raise SystemExit("use either --resume or --init-from, not both")


def _resolve_end_epoch(
    args: argparse.Namespace,
    start_epoch: int,
    start_step: int,
    steps_per_epoch: int,
) -> int:
    """Pipeline epoch target implied by the optional --epochs/--max-steps bounds."""
    if args.epochs is not None:
        end_epoch = args.epochs
        if args.max_steps is not None:
            end_epoch = min(
                end_epoch,
                start_epoch
                + math.ceil((args.max_steps - start_step) / steps_per_epoch),
            )
        return end_epoch
    if args.max_steps is not None:
        return start_epoch + math.ceil((args.max_steps - start_step) / steps_per_epoch)
    return start_epoch + UNLIMITED_EPOCHS


def _resolve_effective_batch_size(args: argparse.Namespace) -> int:
    """Effective optimizer-step batch: micro-batch times gradient accumulation."""
    return int(args.batch_size) * int(args.grad_accum)


def _resolve_steps_per_epoch(
    args: argparse.Namespace, dataset_len: Optional[int]
) -> int:
    """Optimizer steps per pass, based on the effective (accumulated) batch size."""
    effective_batch_size = _resolve_effective_batch_size(args)
    batches_per_epoch = (
        max(1, math.ceil(dataset_len / effective_batch_size))
        if dataset_len is not None
        else None
    )
    if args.steps_per_epoch is not None:
        steps_per_epoch = args.steps_per_epoch
        if batches_per_epoch is not None:
            steps_per_epoch = min(steps_per_epoch, batches_per_epoch)
    elif batches_per_epoch is not None:
        steps_per_epoch = batches_per_epoch
    else:
        raise SystemExit(
            "the dataset does not define __len__; pass --steps-per-epoch to set the "
            "number of optimizer steps per pass"
        )
    if steps_per_epoch <= 0:
        raise SystemExit("steps per epoch must be positive")
    return int(steps_per_epoch)


def _resolve_schedule_steps(args: argparse.Namespace, steps_per_epoch: int) -> int:
    """Horizon of the warmup+cosine schedule; always bounded so warmup is applied."""
    if args.schedule_steps is not None:
        return int(args.schedule_steps)
    if args.max_steps is not None and args.epochs is not None:
        return min(args.max_steps, args.epochs * steps_per_epoch)
    if args.max_steps is not None:
        return args.max_steps
    if args.epochs is not None:
        return args.epochs * steps_per_epoch
    return DEFAULT_SCHEDULE_STEPS
