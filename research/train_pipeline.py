"""Train the research CausalAudioVAE through ``codon.pipeline``.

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

import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Re-export helpers used by existing scripts and notebooks.
from research.audio.callbacks import (
    CleanProgressBar,
    QuietAutoCheckpoint,
    StepLogger,
    StopAtStep,
)
from research.audio.config import resolve_audio_configs, resolve_device
from research.audio.options import (
    DEFAULT_SCHEDULE_STEPS,
    UNLIMITED_EPOCHS,
    _resolve_effective_batch_size,
    _resolve_end_epoch,
    _resolve_schedule_steps,
    _resolve_steps_per_epoch,
    _validate_args,
    build_parser,
)
from research.audio.pipeline import (
    PipelineCausalAudioVAE,
    ResearchAudioAutoencoderPipeline,
)
from research.audio.runner import run_presets
from research.audio.runner import train_once as _train
from research.audio.samples import (
    MelSampleCallback,
    _save_mel_comparison,
    _write_wav,
    load_reference_sample,
)
from research.checkpoint_io import extract_model_state_dict

__all__ = [
    "build_parser",
    "main",
    "run_training",
    "resolve_audio_configs",
    "resolve_device",
    "extract_model_state_dict",
    "DEFAULT_SCHEDULE_STEPS",
    "UNLIMITED_EPOCHS",
    "CleanProgressBar",
    "QuietAutoCheckpoint",
    "StepLogger",
    "StopAtStep",
    "PipelineCausalAudioVAE",
    "ResearchAudioAutoencoderPipeline",
    "MelSampleCallback",
    "load_reference_sample",
    "_resolve_effective_batch_size",
    "_resolve_end_epoch",
    "_resolve_schedule_steps",
    "_resolve_steps_per_epoch",
    "_validate_args",
    "_save_mel_comparison",
    "_write_wav",
]


def run_training(args, model_factory=None):
    return run_presets(args, model_factory, _train, resolve_device)


def main(argv: Optional[list[str]] = None) -> int:
    return run_training(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
