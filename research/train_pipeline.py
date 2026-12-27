"""Train the 42M research CausalAudioVAE through ``codon.pipeline``.

``research/train.py`` bypasses the pipeline framework with a hand-written
PyTorch loop.  This script wires the same model and data into
:class:`codon.pipeline.audio.AudioAutoencoderPipeline`, so training gets the
framework features for free:

  * AdamW + warmup + cosine schedule, gradient accumulation and clipping
    implemented by ``codon.pipeline``;
  * optional EMA weights, CUDA bf16 autocast, optional ``torch.compile`` and
    background batch prefetching;
  * pipeline checkpoints (``last.pt`` / ``final.pt`` / ``interrupted.pt``)
    that also store optimizer, scheduler, EMA, metrics and callback state;
  * a single-line tqdm progress bar; periodic metric logs are opt-in
    (``--log-every``) and checkpoint saves are silent.
  * periodic reconstruction samples (``--sample-every``, default 500 steps):
    ``<output-dir>/samples/step_XXXXXXXX/`` gets ``original.wav``,
    ``reconstructed.wav`` and a side-by-side log-mel comparison PNG.

The model is ``research.model.CausalAudioVAE`` (24M encoder + 18M decoder).
That wrapper returns plain tensors while the pipeline expects an output
object; :class:`PipelineCausalAudioVAE` overrides only ``forward`` to bridge
the two.  Parameters (and therefore ``state_dict`` keys) are identical to the
research model and to the reference model in ``codon.block.vae``, so
checkpoints can be exchanged with ``research/train.py`` and other
``AudioAutoencoderPipeline`` runs.

Examples (run from the repository root):

    python research/train_pipeline.py                 # unlimited steps, stop with Ctrl+C
    python research/train_pipeline.py --epochs 10     # stop after 10 passes over the data
    python research/train_pipeline.py --data D:/Datasets/Wenet_Sub \
        --epochs 10 --batch-size 4 --grad-accum 4 \
        --output-dir research/checkpoints/pipeline
    python research/train_pipeline.py --resume research/checkpoints/pipeline/last.pt
    python research/train_pipeline.py --init-from research/checkpoints/direct/last.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import shutil
import sys
import wave
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codon.data.audio import (
    AudioDataset,
    AudioToWaveform,
    WaveformToMel,
    collate_audio_items,
)
from codon.pipeline.audio import (
    AudioAutoencoderConfig,
    AudioAutoencoderPipeline,
    get_batch_audio_labels,
)
from codon.pipeline.base import PipelinePhase
from codon.pipeline.callback import Callback
from codon.pipeline.callbacks import AutoCheckpoint, ProgressBar
from codon.utils import seed_everything
from research.repa import WenetPairs, add_repa_options, setup_teacher, training_losses
from research.losses import add_audio_options, configure_audio, spectral_loss, stage_scale, check_audio_budget
from research.model import CausalAudioVAE, CausalAudioVAEOutput, align_reconstruction
from research.params import DEFAULT_DECODER_CONFIG, DEFAULT_ENCODER_CONFIG, WIDE_DECODER_CONFIG
from research.train import extract_model_state_dict, parse_json_mapping, resolve_device

# Epoch count handed to the pipeline when training has neither --epochs nor --max-steps.
UNLIMITED_EPOCHS = 2**31 - 1
# Default horizon for linear warmup + cosine decay when the run has no
# --epochs / --max-steps bound. A short (1000-step) cosine decays lr to
# min_lr_ratio long before the 42M model leaves its initial silence plateau,
# so the unbounded default uses a long horizon and effectively holds lr near
# its maximum during early training. After this horizon lr stays at
# min_lr_ratio * lr.
DEFAULT_SCHEDULE_STEPS = 100_000


class PipelineCausalAudioVAE(CausalAudioVAE):
    """Research CausalAudioVAE whose forward pass satisfies the pipeline API.

    ``research.model.CausalAudioVAE`` returns tensors; the audio autoencoder
    pipeline calls ``model(audio, sample_rate=...)`` and reads
    ``output.reconstruction`` / ``output.losses``.  Only ``forward`` differs
    here: the input is validated and padded through
    ``AudioAutoencoder.preprocess``, the latent is encoded/decoded with the
    research model's own methods, and the result is wrapped in
    :class:`research.model.CausalAudioVAEOutput`.
    """

    def forward(
        self,
        x: torch.Tensor,
        sample_rate: Optional[int] = None,
    ) -> CausalAudioVAEOutput:
        original_length = x.shape[-1]
        padded = self.preprocess(x, sample_rate)
        latent = self.encode(padded)
        reconstruction = self.decode(latent, target_length=original_length)
        return CausalAudioVAEOutput(
            reconstruction=reconstruction,
            latent=latent,
            aux={"length": original_length, "frames": latent.shape[-1]},
        )


class ResearchAudioAutoencoderPipeline(AudioAutoencoderPipeline):
    """AudioAutoencoderPipeline that scores the causal model's one-hop delay.

    The encoder emits latent frame ``j`` at input position ``j * hop_length``
    and decoder output block ``j`` only sees latent frames ``<= j``.  Output
    block ``j`` therefore reconstructs input block ``j - 1``: the model output
    lags the target by one hop.  This pipeline compares the aligned segments
    ``reconstruction[..., hop:]`` and ``target[..., :-hop]`` in the loss and
    in ``snr/eval``.
    """

    teacher = None

    training_args = None

    def _extra_state_payload(self):
        extra = super()._extra_state_payload()
        if self.training_args is not None:
            extra["research_args"] = vars(self.training_args).copy()
        if self.teacher is not None:
            extra["repa_state"] = self.teacher.state_dict()
        return extra

    def _load_extra_payload(self, payload):
        super()._load_extra_payload(payload)
        if self.teacher is not None and "repa_state" in payload:
            self.teacher.load_state_dict(payload["repa_state"])

    def train_step(self, batch):
        if self.training_args is not None:
            scale = stage_scale(self.training_args, self.state.global_step)
            self._model.latent_noise = scale * self.training_args.latent_noise
        return super().train_step(batch)

    def _extra_training_losses(self, output, batch, chunk):
        if self.training_args is None:
            return {}
        scale = stage_scale(self.training_args, self.state.global_step)
        texts = batch["text"][chunk] if self.teacher else None
        return training_losses(self._model, self.teacher, output.latent, texts, self.training_args, scale)

    def _alignment_shift(self) -> int:
        return max(0, int(getattr(self._model, "hop_length", 0) or 0))

    def _aligned_pair(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return align_reconstruction(reconstruction, target, self._alignment_shift())

    def _recon_loss(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        reconstruction, target = self._aligned_pair(reconstruction, target)
        loss = super()._recon_loss(reconstruction, target)
        weight = getattr(self, "spectral_weight", 0.0)
        if weight:
            loss = loss + weight * spectral_loss(reconstruction, target)
        return loss

    def evaluate(self, dataset=None) -> dict[str, float]:
        if dataset is None:
            return {}
        was_training = self._model.training
        self._model.eval()
        total_loss = 0.0
        total_snr = 0.0
        total = 0
        use_ema = bool(getattr(self.config, "eval_use_ema", True))
        recon_weight = float(getattr(self.config, "recon_weight", 1.0))
        quant_weight = float(getattr(self.config, "quant_weight", 1.0))
        with torch.no_grad(), self._ema_context(use_ema):
            for batch in self._iter_batches(dataset, shuffle=False):
                audio, _ = self._batch_inputs(batch)
                output = self._model(audio, sample_rate=self.config.sample_rate)
                recon = self._recon_loss(output.reconstruction, audio)
                quant = self._quant_loss(output)
                loss = recon_weight * recon + quant_weight * quant
                aligned_recon, aligned_audio = self._aligned_pair(
                    output.reconstruction, audio
                )
                signal = aligned_audio.pow(2).mean()
                noise = (aligned_recon - aligned_audio).pow(2).mean()
                snr = 10.0 * torch.log10((signal / (noise + 1e-8)).clamp(min=1e-8))
                count = int(audio.shape[0])
                total_loss += float(loss.detach().item()) * count
                total_snr += float(snr.detach().item()) * count
                total += count
        self._model.train(was_training)
        return {
            "loss/eval": total_loss / max(1, total),
            "snr/eval": total_snr / max(1, total),
        }


class StopAtStep(Callback):
    """Ask the pipeline loop to stop once ``global_step`` reaches ``max_steps``."""

    def __init__(self, max_steps: int) -> None:
        self.max_steps = int(max_steps)
        self.stop_requested = False

    def on_step_end(self, pipeline, step_metrics) -> None:
        if pipeline.state.global_step >= self.max_steps:
            self.stop_requested = True


class StepLogger(Callback):
    """Optional periodic metric line, written without breaking the tqdm bar."""

    def __init__(self, interval: int = 10, keys: Optional[tuple[str, ...]] = None) -> None:
        self.interval = int(interval)
        self.keys = keys

    def on_step_end(self, pipeline, step_metrics) -> None:
        state = pipeline.state
        if self.interval <= 0 or state.global_step % self.interval != 0:
            return
        keys = self.keys or tuple(pipeline.metrics.keys())
        parts = [f"{key}={pipeline.metrics.running_avg(key):.4f}" for key in keys]
        tqdm.write(f"[E{state.epoch + 1} S{state.global_step}] " + " ".join(parts))


class CleanProgressBar(ProgressBar):
    """ProgressBar with an explicit total, or a per-epoch total from the dataset scan."""

    def __init__(
        self,
        pipeline,
        total: Optional[int] = None,
        *,
        epoch_total: Optional[int] = None,
        desc: str = "Training",
        metric_refresh_steps: int = 10,
    ) -> None:
        super().__init__(pipeline, desc=desc, metric_refresh_steps=metric_refresh_steps)
        self._total_override = total
        self._epoch_total = epoch_total
        # With no run horizon (--epochs / --max-steps), the bar tracks one full
        # pass over the scanned training set and resets at every epoch.
        self._per_epoch = total is None and epoch_total is not None

    def _total(self, pipeline) -> Optional[int]:
        if self._total_override is not None:
            return self._total_override
        return self._epoch_total

    def _description(self, pipeline) -> str:
        if self._per_epoch:
            return f"{self.desc} E{pipeline.state.epoch + 1}"
        return self.desc

    def on_train_start(self, pipeline) -> None:
        self._loss_str = ""
        self._loss_synced_step = None
        self.pbar = tqdm(
            total=self._total(pipeline),
            initial=0 if self._per_epoch else pipeline.state.global_step,
            desc=self._description(pipeline),
            dynamic_ncols=True,
        )

    def on_epoch_start(self, pipeline) -> None:
        if self.pbar is not None and self._per_epoch:
            self.pbar.reset(total=self._epoch_total)
            self.pbar.set_description(self._description(pipeline), refresh=False)

    def _postfix(self, pipeline, metrics) -> dict:
        if self._per_epoch:
            return {"Step": pipeline.state.global_step}
        return {}


class QuietAutoCheckpoint(AutoCheckpoint):
    """AutoCheckpoint with the same save policy but no console output."""

    def _save(self, tag: str, wait: bool = True) -> None:
        path = self.pipeline.save_checkpoint(
            os.path.join(self.dir, f"{tag}.pt"),
            wait=wait,
            stream_shards=self.stream_shards,
        )
        if tag in ("last", "interrupted", "emergency"):
            return
        self._ckpts.append(path)
        while len(self._ckpts) > self.keep:
            victim = self._ckpts.pop(0)
            try:
                if os.path.isdir(victim):
                    shutil.rmtree(victim)
                else:
                    os.remove(victim)
            except OSError:
                pass

    def on_train_end(self, pipeline) -> None:
        if pipeline.state.interrupted:
            return
        if pipeline.state.phase == PipelinePhase.FINISHED:
            self._save("final")
            self._save("last")
        else:
            self._save("emergency")
            self._save("last")


def _write_wav(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    """Write a ``[C, T]`` or ``[T]`` waveform tensor as a PCM16 wav file."""
    samples = waveform.detach().to("cpu", torch.float32)
    if samples.ndim == 1:
        samples = samples.unsqueeze(0)
    if samples.ndim != 2:
        raise ValueError(f"expected waveform [C, T] or [T], got {tuple(samples.shape)}")
    pcm = (samples.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
    pcm = pcm.transpose(0, 1).contiguous()  # [T, C]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(int(pcm.shape[1]))
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.numpy().tobytes())


def load_reference_sample(dataset, index: int = 0) -> torch.Tensor:
    """Load one deterministic clip ``[1, C, T]`` from the training dataset."""
    if isinstance(dataset, torch.utils.data.DataLoader):
        batch = next(iter(dataset))
        select = True
    elif isinstance(dataset, torch.utils.data.Dataset):
        batch = collate_audio_items([dataset[index]])
        select = False
    else:
        batch = next(iter(dataset))
        select = True
    audio, _ = get_batch_audio_labels(batch)
    audio = audio.detach().to("cpu", torch.float32)
    if audio.ndim == 1:
        audio = audio.view(1, 1, -1)
    elif audio.ndim == 2:
        audio = audio.unsqueeze(0)
    elif audio.ndim != 3:
        raise ValueError(f"expected audio [B, C, T], got {tuple(audio.shape)}")
    if audio.shape[0] == 0:
        raise ValueError("the sample batch is empty")
    clip_index = min(index, audio.shape[0] - 1) if select else 0
    return audio[clip_index : clip_index + 1].contiguous()


def _save_mel_comparison(
    path: Path,
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    *,
    sample_rate: int,
    step: int,
    snr: float,
    mel_bins: int = 80,
) -> None:
    """Save original vs reconstructed Whisper-style log-mel spectrograms."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("saving the mel comparison requires matplotlib") from exc
    length = min(original.shape[-1], reconstructed.shape[-1])
    original = original[..., :length]
    reconstructed = reconstructed[..., :length]
    frames = max(1, length // 160 + 1)
    to_mel = WaveformToMel(
        num_mel_bins=mel_bins,
        sample_rate=sample_rate,
        max_frames=frames,
    )
    mels = [to_mel(original), to_mel(reconstructed)]
    stacked = torch.stack(mels)
    vmin = float(stacked.min().item())
    vmax = float(stacked.max().item())
    if vmax <= vmin:
        vmax = vmin + 1.0
    figure = Figure(figsize=(10.0, 4.8), dpi=120)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    image = None
    for axis, mel, title in zip(axes, mels, ("Original", "Reconstructed")):
        image = axis.imshow(
            mel.numpy(),
            aspect="auto",
            origin="lower",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_ylabel("mel bin")
    axes[0].set_title(f"step {step} | SNR {snr:.2f} dB", loc="right", fontsize=10)
    axes[-1].set_xlabel("frames")
    figure.colorbar(image, ax=list(axes), label="log10 power", pad=0.01)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


class MelSampleCallback(Callback):
    """Periodically save audio + log-mel comparison of a fixed clip."""

    def __init__(
        self,
        pipeline,
        reference: torch.Tensor,
        directory: Path | str,
        every_steps: int,
        sample_rate: int,
        mel_bins: int = 80,
    ) -> None:
        self.pipeline = pipeline
        self.reference = reference.detach().to("cpu", torch.float32)
        self.directory = Path(directory)
        self.every_steps = int(every_steps)
        self.sample_rate = int(sample_rate)
        self.mel_bins = int(mel_bins)
        self._last_step: Optional[int] = None

    def on_step_end(self, pipeline, step_metrics) -> None:
        step = pipeline.state.global_step
        if self.every_steps <= 0 or step % self.every_steps != 0 or step == self._last_step:
            return
        self._generate(step)

    def on_train_end(self, pipeline) -> None:
        step = pipeline.state.global_step
        if self.every_steps <= 0 or step <= 0 or step == self._last_step:
            return
        self._generate(step)

    def _generate(self, step: int) -> None:
        pipeline = self.pipeline
        if not getattr(pipeline, "_setup_done", True):
            pipeline.setup()
        audio = self.reference.to(pipeline.device)
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        use_ema = bool(getattr(pipeline.config, "eval_use_ema", True))
        was_training = pipeline.model.training
        pipeline.model.eval()
        try:
            with torch.no_grad(), pipeline._ema_context(use_ema):
                output = pipeline.model(audio, sample_rate=self.sample_rate)
        finally:
            pipeline.model.train(was_training)
        reconstructed = output.reconstruction.detach().to("cpu", torch.float32)
        original = audio[:1].detach().to("cpu", torch.float32)
        length = min(original.shape[-1], reconstructed.shape[-1])
        original = original[..., :length]
        reconstructed = reconstructed[..., :length]
        shift = max(0, int(getattr(pipeline.model, "hop_length", 0) or 0))
        aligned_original = original
        aligned_reconstructed = reconstructed
        if shift > 0 and length > shift:
            aligned_original = original[..., :-shift]
            aligned_reconstructed = reconstructed[..., shift:]
            # Shift the reconstruction back onto the original timeline so the
            # two wav files line up sample-for-sample when listened to together.
            reconstructed = F.pad(aligned_reconstructed, (0, shift))
        signal = aligned_original.pow(2).mean()
        noise = (aligned_reconstructed - aligned_original).pow(2).mean()
        snr = float(10.0 * torch.log10((signal / (noise + 1e-8)).clamp(min=1e-8)))
        sample_dir = self.directory / f"step_{step:08d}"
        _write_wav(sample_dir / "original.wav", original[0], self.sample_rate)
        _write_wav(sample_dir / "reconstructed.wav", reconstructed[0], self.sample_rate)
        _save_mel_comparison(
            sample_dir / "mel_comparison.png",
            aligned_original[0],
            aligned_reconstructed[0],
            sample_rate=self.sample_rate,
            step=step,
            snr=snr,
            mel_bins=self.mel_bins,
        )
        self._last_step = step
        tqdm.write(f"[sample] step {step}: SNR {snr:.2f} dB -> {sample_dir}")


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
        default=str(ROOT / "research" / "checkpoints" / "pipeline"),
        help="directory for pipeline checkpoints (last.pt / final.pt / interrupted.pt)",
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--duration", type=float, default=1.0, help="training clip duration in seconds")
    parser.add_argument(
        "--random-crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="randomly crop long clips instead of taking their head",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="micro-batch size per forward pass")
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
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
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
    add_audio_options(parser)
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
    parser.add_argument("--no-progress", action="store_true", help="disable the tqdm progress bar")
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
        help=f"JSON object overriding the default encoder config {DEFAULT_ENCODER_CONFIG}",
    )
    parser.add_argument(
        "--decoder-config",
        default=None,
        help=f"JSON object overriding the default decoder config {DEFAULT_DECODER_CONFIG}",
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
        raise SystemExit(f"--sample-index must be non-negative, got {args.sample_index}")
    if args.steps_per_epoch is not None and args.steps_per_epoch <= 0:
        raise SystemExit(f"--steps-per-epoch must be positive, got {args.steps_per_epoch}")
    if args.schedule_steps is not None and args.schedule_steps <= 0:
        raise SystemExit(f"--schedule-steps must be positive, got {args.schedule_steps}")
    if args.num_workers > 0 and args.prefetch_factor <= 0:
        raise SystemExit(f"--prefetch-factor must be positive, got {args.prefetch_factor}")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise SystemExit(f"--min-lr-ratio must be in [0, 1], got {args.min_lr_ratio}")
    if not 0.0 < args.ema_decay <= 1.0:
        raise SystemExit(f"--ema-decay must be in (0, 1], got {args.ema_decay}")
    if args.eval_every is not None and args.eval_every <= 0:
        raise SystemExit(f"--eval-every must be positive or None, got {args.eval_every}")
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
                start_epoch + math.ceil((args.max_steps - start_step) / steps_per_epoch),
            )
        return end_epoch
    if args.max_steps is not None:
        return start_epoch + math.ceil((args.max_steps - start_step) / steps_per_epoch)
    return start_epoch + UNLIMITED_EPOCHS


def _resolve_effective_batch_size(args: argparse.Namespace) -> int:
    """Effective optimizer-step batch: micro-batch times gradient accumulation."""
    return int(args.batch_size) * int(args.grad_accum)


def _resolve_steps_per_epoch(args: argparse.Namespace, dataset_len: Optional[int]) -> int:
    """Optimizer steps per pass, based on the effective (accumulated) batch size."""
    effective_batch_size = _resolve_effective_batch_size(args)
    batches_per_epoch = (
        max(1, math.ceil(dataset_len / effective_batch_size)) if dataset_len is not None else None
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


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    seed_everything(args.seed, verbose=False)

    device = resolve_device(args.device)
    encoder_config = parse_json_mapping(args.encoder_config, "encoder", DEFAULT_ENCODER_CONFIG)
    decoder_config = parse_json_mapping(args.decoder_config, "decoder", WIDE_DECODER_CONFIG if args.decoder_size == "wide" else DEFAULT_DECODER_CONFIG)

    model = PipelineCausalAudioVAE(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        sample_rate=args.sample_rate,
    )
    configure_audio(model, args)
    check_audio_budget(model)
    teacher = setup_teacher(model, args, device)
    check_audio_budget(model)
    counts = model.parameter_counts()
    print(
        f"model: research.CausalAudioVAE encoder={counts['encoder']:,} "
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

    dataset = WenetPairs(args) if teacher is not None else AudioDataset(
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
    pipeline = ResearchAudioAutoencoderPipeline(config, model=model, callbacks=callbacks)
    pipeline.spectral_weight = args.spectral_weight
    pipeline.teacher = teacher
    pipeline.training_args = args
    if teacher is not None:
        teacher.calibrate(dataset)
    if args.log_every > 0:
        pipeline.callbacks.append(
            StepLogger(
                interval=args.log_every,
                keys=("loss/train", "loss/recon", "loss/repa", "loss/contrast", "loss/variance", "lr"),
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
    sample_text = f" | sample every {args.sample_every}" if args.sample_every > 0 else ""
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


if __name__ == "__main__":
    raise SystemExit(main())
