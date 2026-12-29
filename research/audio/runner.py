"""Build and execute the shared audio training pipeline."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Optional

import torch

from codon.data.audio import (
    AudioDataset,
    AudioToWaveform,
)
from codon.pipeline.audio import (
    AudioAutoencoderConfig,
)
from codon.utils import seed_everything
from research.audio.callbacks import (
    CleanProgressBar,
    QuietAutoCheckpoint,
    StepLogger,
    StopAtStep,
)
from research.audio.config import resolve_audio_configs, resolve_device
from research.audio.options import (
    _resolve_effective_batch_size,
    _resolve_end_epoch,
    _resolve_schedule_steps,
    _resolve_steps_per_epoch,
    _validate_args,
)
from research.audio.pipeline import (
    PipelineCausalAudioVAE,
    ResearchAudioAutoencoderPipeline,
)
from research.audio.samples import (
    MelSampleCallback,
    load_reference_sample,
)
from research.checkpoint_io import extract_model_state_dict
from research.losses import check_audio_budget, configure_audio
from research.repa import WenetPairs, setup_teacher


def run_training(args, model_factory=None):
    return run_presets(args, model_factory, train_once, resolve_device)


def run_presets(args, model_factory, train_once, resolve_device):
    """Shared pipeline lifecycle for the research and start/ entry points."""
    _validate_args(args)
    if args.model_size != "auto":
        return train_once(args, model_factory)
    if (
        args.resume
        or args.init_from
        or args.encoder_config
        or args.decoder_config
        or args.decoder_size != "base"
    ):
        raise SystemExit(
            "--model-size auto is for fresh preset runs. Specify a fixed size for existing weights or overrides."
        )
    import gc

    for size in ("128m", "96m", "64m"):
        run = argparse.Namespace(**vars(args))
        run.model_size = size
        run.output_dir = str(Path(args.output_dir) / size)
        if any(Path(run.output_dir).glob("*.pt")):
            raise SystemExit(
                f"Checkpoints exist in {run.output_dir}. Use a fresh output or resume with --model-size {size}."
            )
        try:
            return train_once(run, model_factory)
        except torch.cuda.OutOfMemoryError:
            if size == "64m" or resolve_device(args.device).type != "cuda":
                raise
            print(
                f"CUDA OOM at {size}. Restarting with the next smaller preset.",
                flush=True,
            )
        gc.collect()
        torch.cuda.empty_cache()


def train_once(args, model_factory=None):

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    seed_everything(args.seed, verbose=False)

    device = resolve_device(args.device)
    encoder_config, decoder_config = resolve_audio_configs(args)
    if model_factory is None:
        model = PipelineCausalAudioVAE(
            encoder_config=encoder_config,
            decoder_config=decoder_config,
            sample_rate=args.sample_rate,
        )
    else:
        model = model_factory(args, encoder_config, decoder_config)
    configure_audio(model, args)
    check_audio_budget(model)
    teacher = setup_teacher(model, args, device)
    check_audio_budget(model)
    counts = model.parameter_counts()
    print(
        f"model: {type(model).__name__} encoder={counts['encoder']:,} "
        f"decoder={counts['decoder']:,} total={counts['total']:,} "
        f"latent_dim={model.latent_dim} hop_length={model.hop_length}",
        flush=True,
    )

    if args.init_from:
        init_path = Path(args.init_from).expanduser()
        if not init_path.exists():
            raise SystemExit(f"--init-from checkpoint does not exist: {init_path}")
        model.load_state_dict(extract_model_state_dict(init_path), strict=True)
        print(f"initialized model weights from {init_path}", flush=True)

    dataset = (
        WenetPairs(args)
        if teacher is not None
        else AudioDataset(
            args.data,
            transforms=AudioToWaveform(
                sample_rate=args.sample_rate,
                duration=args.duration,
                mono=True,
                random_crop=bool(args.random_crop),
            ),
            sample_rate=args.sample_rate,
            mono=True,
        )
    )
    try:
        dataset_len: Optional[int] = len(dataset)
    except TypeError:
        dataset_len = None

    sample_reference: Optional[torch.Tensor] = None
    if args.sample_every > 0:
        missing = [
            name
            for name in ("torchaudio", "matplotlib")
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            raise SystemExit(
                f"--sample-every requires {' and '.join(missing)}; install the package(s) "
                "or pass --sample-every 0"
            )
        try:
            sample_reference = load_reference_sample(dataset, args.sample_index)
        except (IndexError, StopIteration, TypeError, ValueError) as exc:
            raise SystemExit(
                f"could not load the sample clip at --sample-index {args.sample_index}: {exc}"
            ) from exc

    effective_batch_size = _resolve_effective_batch_size(args)
    steps_per_epoch = _resolve_steps_per_epoch(args, dataset_len)

    # Run bound used only for the progress-bar total; None means unlimited.
    if args.max_steps is not None and args.epochs is not None:
        run_steps = min(args.max_steps, args.epochs * steps_per_epoch)
    elif args.max_steps is not None:
        run_steps = args.max_steps
    elif args.epochs is not None:
        run_steps = args.epochs * steps_per_epoch
    else:
        run_steps = None
    # The pipeline creates its warmup+cosine scheduler only when max_steps is
    # set, so pass the schedule horizon even for unlimited runs. Training is
    # still only bounded by --epochs / StopAtStep (--max-steps).
    schedule_steps = _resolve_schedule_steps(args, steps_per_epoch)

    # Console output is produced only by callbacks registered below: the
    # framework's own ProgressBar / AutoCheckpoint are disabled in the config
    # so nothing prints outside this script's compact layout.
    callbacks = []
    if args.max_steps is not None:
        callbacks.append(StopAtStep(args.max_steps))

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = AudioAutoencoderConfig(
        autoencoder_type="causal_audio_vae",
        model_kwargs={},  # the research model instance is passed to the pipeline directly
        recon_loss=args.recon_loss,
        spectral_weight=args.spectral_weight,
        recon_weight=1.0,
        quant_weight=1.0,
        compiled=bool(args.compile),
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        max_steps=schedule_steps,
        grad_accum_steps=args.grad_accum,
        use_ema=bool(args.use_ema),
        ema_decay=args.ema_decay,
        ckpt_dir=str(output_dir),
        save_every_steps=0,  # checkpoint saves go through QuietAutoCheckpoint
        use_progress=False,  # progress is drawn by CleanProgressBar
        device=str(device),
        # main() already called seed_everything(verbose=False); leaving the
        # pipeline seed unset avoids its duplicate "[Info] Random seed set" line.
        seed=None,
        sample_rate=args.sample_rate,
        duration=args.duration,
        num_workers=args.num_workers,
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=args.prefetch_factor,
        batch_size=effective_batch_size,
        eval_every_epochs=args.eval_every,
    )
    pipeline = ResearchAudioAutoencoderPipeline(
        config, model=model, callbacks=callbacks
    )
    pipeline.teacher = teacher
    pipeline.training_args = args
    if teacher is not None:
        teacher.calibrate(dataset)
    if args.log_every > 0:
        pipeline.callbacks.append(
            StepLogger(
                interval=args.log_every,
                keys=(
                    "loss/train",
                    "loss/recon",
                    "loss/repa",
                    "loss/contrast",
                    "loss/variance",
                    "lr",
                ),
            )
        )
    if not args.no_progress:
        if run_steps is None:
            # Unlimited run: scan-based steps_per_epoch is the bar total and the
            # bar restarts on every pass over the training set.
            pipeline.callbacks.append(
                CleanProgressBar(pipeline, epoch_total=steps_per_epoch)
            )
        else:
            pipeline.callbacks.append(CleanProgressBar(pipeline, total=run_steps))
    if sample_reference is not None:
        pipeline.callbacks.append(
            MelSampleCallback(
                pipeline,
                reference=sample_reference,
                directory=output_dir / "samples",
                every_steps=args.sample_every,
                sample_rate=args.sample_rate,
            )
        )
    pipeline.callbacks.append(
        QuietAutoCheckpoint(
            pipeline,
            directory=str(output_dir),
            every_steps=args.save_every,
            keep_last=3,
        )
    )

    start_step = 0
    if args.resume:
        resume_path = Path(args.resume).expanduser()
        if not resume_path.exists():
            raise SystemExit(f"--resume checkpoint does not exist: {resume_path}")
        try:
            pipeline.load_checkpoint(str(resume_path))
        except ValueError as exc:
            raise SystemExit(
                "--resume expects a pipeline checkpoint (for example last.pt written by "
                "this script or by AudioAutoencoderPipeline); use --init-from to "
                f"initialize weights from a research/train.py checkpoint. Details: {exc}"
            ) from exc
        pipeline.state.interrupted = False
        start_step = pipeline.state.global_step
        print(
            f"resumed from {resume_path}: step={start_step} epoch={pipeline.state.epoch}",
            flush=True,
        )
    start_epoch = pipeline.state.epoch
    if args.max_steps is not None and start_step >= args.max_steps:
        print(
            f"start step {start_step} >= max_steps {args.max_steps}; nothing to train",
            flush=True,
        )
        return 0

    # One loop iteration advances the pipeline's epoch counter by one and runs
    # at most `steps_per_epoch` optimizer steps; StopAtStep ends training
    # exactly on the --max-steps-th step when that cap is lower than --epochs.
    num_epochs = _resolve_end_epoch(args, start_epoch, start_step, steps_per_epoch)

    if num_epochs <= start_epoch:
        print(
            f"start epoch {start_epoch} >= epochs {args.epochs}; nothing to train",
            flush=True,
        )
        return 0

    max_steps_text = "unlimited" if args.max_steps is None else str(args.max_steps)
    epochs_text = "unlimited" if args.epochs is None else str(args.epochs)
    schedule_text = f"warmup({args.warmup_steps})+cosine({schedule_steps})"
    dataset_text = dataset_len if dataset_len is not None else "unknown"
    sample_text = (
        f" | sample every {args.sample_every}" if args.sample_every > 0 else ""
    )
    print(
        f"train: {dataset_text} clips | batch {args.batch_size} x accum {args.grad_accum} "
        f"(effective {effective_batch_size}) | "
        f"steps/epoch {steps_per_epoch} | epochs {epochs_text} | max steps {max_steps_text} | "
        f"lr {schedule_text} | device {device}{sample_text}",
        flush=True,
    )
    metrics = pipeline.train(
        dataset,
        num_epochs=num_epochs,
        steps_per_epoch=steps_per_epoch,
        use_amp=bool(args.amp),
        eval_every_epochs=args.eval_every,
        eval_dataset=dataset if args.eval_every else None,
        prefetch_batches=args.prefetch_batches,
    )

    final_step = pipeline.state.global_step
    step_target = f"/{args.max_steps}" if args.max_steps is not None else ""
    print(
        f"finished: step={final_step}{step_target} epoch={pipeline.state.epoch}",
        flush=True,
    )
    if metrics:
        print(
            "metrics: " + " ".join(f"{k}={v:.6f}" for k, v in sorted(metrics.items())),
            flush=True,
        )
    saved = [
        name
        for name in ("last.pt", "final.pt", "interrupted.pt", "emergency.pt")
        if (output_dir / name).exists()
    ]
    if saved:
        print(
            "checkpoints: " + ", ".join(str(output_dir / name) for name in saved),
            flush=True,
        )
    if (
        not pipeline.state.interrupted
        and args.max_steps is not None
        and args.epochs is None
        and final_step < args.max_steps
    ):
        print(
            f"warning: stopped at step {final_step} < max_steps {args.max_steps}; the "
            "dataset stream yielded fewer batches than --steps-per-epoch",
            flush=True,
        )
    return 0
