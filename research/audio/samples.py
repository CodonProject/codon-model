"""Reference audio and reconstruction previews."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

from codon.data.audio import (
    WaveformToMel,
    collate_audio_items,
)
from codon.pipeline.audio import (
    get_batch_audio_labels,
)
from codon.pipeline.callback import Callback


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
        if (
            self.every_steps <= 0
            or step % self.every_steps != 0
            or step == self._last_step
        ):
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
