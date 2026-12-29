"""Step limits, progress and checkpoint callbacks."""

from __future__ import annotations

import os
import shutil
from typing import Optional

from tqdm import tqdm

from codon.pipeline.base import PipelinePhase
from codon.pipeline.callback import Callback
from codon.pipeline.callbacks import AutoCheckpoint, ProgressBar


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

    def __init__(
        self, interval: int = 10, keys: Optional[tuple[str, ...]] = None
    ) -> None:
        self.interval = int(interval)
        self.keys = keys

    def on_step_end(self, pipeline, step_metrics) -> None:
        state = pipeline.state
        if self.interval <= 0 or state.global_step % self.interval != 0:
            return
        keys = self.keys or tuple(pipeline.metrics.keys())
        parts = [
            f"lr={step_metrics['lr']:.3e}"
            if key == "lr"
            else f"{key}={pipeline.metrics.running_avg(key):.4f}"
            for key in keys
        ]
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
