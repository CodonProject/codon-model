'''Shared built-in callbacks for the training pipelines.

`PretrainPipeline` and `SFTPipeline` used to carry separate `_ProgressBar`
and `_AutoCheckpoint` implementations. The progress bars only differed in
their total and extra postfix fields; the checkpoint callbacks duplicated the
`last` / `final` / `interrupted` / `emergency` save policy (including the
`interrupted` early return in `on_train_end`, which was easy to get wrong per
copy). Both behaviours now live here:

* `ProgressBar` - one tqdm bar; subclasses override `_total` / `_postfix`.
* `AutoCheckpoint` - periodic `last.pt`, normal `final.pt`, and
  `interrupted` / `emergency` saves on Ctrl+C / abnormal exit; subclasses can
  hook `on_epoch_end` (e.g. SFT stage exports) without touching the policy.
'''

import os
import shutil

import torch
from tqdm import tqdm

from codon.pipeline.base import PipelinePhase
from codon.pipeline.callback import Callback


class ProgressBar(Callback):
    '''Single tqdm progress bar driven by `on_step_end`.

    The default total is `pipeline.total_steps`; the default postfix shows
    loss and learning rate. Subclasses add their own fields / totals.
    '''

    def __init__(self, pipeline, desc: str = 'Training', metric_refresh_steps: int = 10) -> None:
        self.pipeline = pipeline
        self.desc = desc
        self.pbar = None
        # A device-side loss tensor is only materialised every
        # `metric_refresh_steps` steps; in between the bar reuses the cached
        # string so training is not serialised by a host sync every step.
        self.metric_refresh_steps = max(1, int(metric_refresh_steps))
        self._loss_str = ''
        self._loss_synced_step = None

    # --------------------------------------------------------- subclass hooks
    def _total(self, pipeline) -> int:
        return pipeline.total_steps

    def _postfix(self, pipeline, metrics) -> dict:
        return {}

    # ------------------------------------------------------------------ hooks
    def on_train_start(self, pipeline):
        self._loss_str = ''
        self._loss_synced_step = None
        self.pbar = tqdm(
            total=self._total(pipeline),
            initial=pipeline.state.global_step,  # continue after resume
            desc=self.desc,
            dynamic_ncols=True,
        )

    def on_step_end(self, pipeline, metrics):
        if self.pbar is None:
            return
        loss = metrics.get('loss/train', 0.0)
        step = pipeline.state.global_step
        if isinstance(loss, torch.Tensor):
            due = (self._loss_synced_step is None or
                   step - self._loss_synced_step >= self.metric_refresh_steps)
            if due:
                self._loss_str = f"{float(loss.detach().reshape(()).item()):.4f}"
                self._loss_synced_step = step
            loss_str = self._loss_str
        else:
            loss_str = f"{loss:.4f}"
            self._loss_str = loss_str
        postfix = {
            'Loss': loss_str,
            'LR': f"{metrics.get('lr', 0.0):.2e}",
        }
        postfix.update(self._postfix(pipeline, metrics))
        self.pbar.set_postfix(postfix)
        self.pbar.update(1)

    def on_train_end(self, pipeline):
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None


class AutoCheckpoint(Callback):
    '''Periodic `last.pt` + normal `final.pt` + interrupt/abnormal emergency save.

    Save policy:

    * every `every_steps` steps - `last.pt` (rolling, not pruned);
    * Ctrl+C - `interrupted.pt` + `last.pt` (the base pipeline keeps the phase
      at `INTERRUPTED` and `on_train_end` early-returns, so nothing is stored
      twice);
    * normal end (`FINISHED`) - `final.pt` + `last.pt`;
    * abnormal end - `emergency.pt` + `last.pt`.

    Only tagged saves (`ckpt-0001`, ...) are tracked for `keep_last` pruning;
    rolling tags are always overwritten in place.
    '''

    def __init__(self, pipeline, directory: str, every_steps: int, keep_last: int = 3,
                 stream_shards: bool = False) -> None:
        self.pipeline = pipeline
        self.dir = directory
        self.every = every_steps
        self.keep = keep_last
        self.stream_shards = stream_shards
        self._ckpts = []
        os.makedirs(directory, exist_ok=True)

    def _save(self, tag: str, wait: bool = True) -> None:
        path = self.pipeline.save_checkpoint(
            os.path.join(self.dir, f'{tag}.pt'), wait=wait,
            stream_shards=self.stream_shards)
        tqdm.write(f'[*] Checkpoint saved to {path}')
        if tag in ('last', 'interrupted', 'emergency'):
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

    def on_step_end(self, pipeline, metrics):
        if self.every and pipeline.state.global_step % self.every == 0:
            # periodic rolling checkpoint is written in the background so the
            # training loop is not stalled by torch.save; final/interrupted
            # saves below stay synchronous.
            self._save('last', wait=False)

    def on_interrupt(self, pipeline):
        self._save('interrupted')
        self._save('last')

    def on_train_end(self, pipeline):
        # The base pipeline calls this from its `finally` block. On Ctrl+C the
        # `on_interrupt` hook already stored `interrupted` + `last`; do not
        # overwrite them with another pair here.
        if pipeline.state.interrupted:
            return
        if pipeline.state.phase == PipelinePhase.FINISHED:
            self._save('final')
            self._save('last')
        else:
            tqdm.write('[!] Training ended abnormally — saving emergency checkpoint')
            self._save('emergency')
            self._save('last')
