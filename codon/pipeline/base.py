from codon.pipeline.callback import Callback
from codon.mixins import SafecodeMixin
from torch.optim import Optimizer

import random
import json
import tempfile
import time
import os
import inspect
import queue
import threading

from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, List, Dict, Callable, Iterator, Any, Type, Union

import torch
import torch.nn as nn


#: Multimodal / structural batch fields a training step may pass straight to ``forward``.
#: Everything besides ``input_ids`` is optional: text batches only yield input_ids (+ attention_mask).
MODEL_BATCH_KEYS: tuple = (
    'input_ids',
    'images', 'image_patch_indices', 'image_patch_id',
    'audios', 'audio_patch_indices', 'audio_patch_id',
    'actions', 'action_patch_indices', 'action_patch_id',
    'proprios', 'proprio_patch_indices', 'proprio_patch_id',
    'tactiles', 'tactile_patch_indices', 'tactile_patch_id',
    'attention_mask',
)

#: batch field name -> ``forward`` parameter name (Session/datasets follow HF's attention_mask naming)
MODEL_BATCH_ALIASES: Dict[str, str] = {'attention_mask': 'mask'}


def move_to_device(value, device, non_blocking: bool = False):
    '''Recursively move (possibly nested) tensors to the device.

    Multimodal ``images`` may be a flat list or one sub-list per batch row; flattening would lose
    batch ownership, so containers are rebuilt level by level instead of flattened.

    ``non_blocking`` uses asynchronous H2D copies for CPU tensors; combine it with pinned
    memory (see ``_BatchPrefetcher``) so the copy actually overlaps with compute.
    '''
    if isinstance(value, torch.Tensor):
        if non_blocking and value.device.type == 'cpu':
            return value.to(device, non_blocking=True)
        return value.to(device)
    if isinstance(value, list):
        return [move_to_device(v, device, non_blocking) for v in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device, non_blocking) for v in value)
    if isinstance(value, dict):
        return {k: move_to_device(v, device, non_blocking) for k, v in value.items()}
    return value


def pin_memory_value(value):
    '''Recursively pin (page-lock) CPU tensors so later H2D copies can be asynchronous.'''
    if isinstance(value, torch.Tensor):
        if value.device.type == 'cpu' and not value.is_pinned():
            try:
                return value.pin_memory()
            except (RuntimeError, TypeError):
                return value
        return value
    if isinstance(value, list):
        return [pin_memory_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(pin_memory_value(v) for v in value)
    if isinstance(value, dict):
        return {k: pin_memory_value(v) for k, v in value.items()}
    return value


class _BatchPrefetcher:
    '''Background producer keeping up to ``max_prefetch`` batches ready ahead of the training loop.

    Dataset / collation work (Python-heavy tokenization, image decoding, CPU transforms) runs in a
    worker thread and overlaps with the GPU compute of the current step.  When ``pin_memory`` is on
    CPU tensors are page-locked so the consumer can use non-blocking H2D copies.
    '''

    def __init__(self, batches, max_prefetch: int, pin_memory: bool = False):
        self._iter = iter(batches)
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_prefetch)))
        self._stop = threading.Event()
        self._pin = pin_memory
        self._thread = threading.Thread(
            target=self._run, daemon=True, name='codon-data-prefetch')
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        try:
            while not self._stop.is_set():
                try:
                    batch = next(self._iter)
                except StopIteration:
                    break
                if self._pin:
                    batch = pin_memory_value(batch)
                if not self._put((True, batch)):
                    break
        except BaseException as exc:  # surface dataset errors on the consumer thread
            self._put((False, exc))
        finally:
            # sentinel distinguishes clean end-of-stream from a stored exception
            self._put((False, None))

    def __iter__(self):
        return self

    def __next__(self):
        ok, item = self._queue.get()
        if not ok:
            if item is None:
                raise StopIteration
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def resolve_compile_mode(mode: str, model=None, device=None) -> str:
    '''Resolve a ``compile_mode`` value; ``'auto'`` picks a safe mode for the model stack.

    ``reduce-overhead`` uses CUDA Graphs and helps dispatch-bound stacks such as
    ``HyperStack`` (~20k kernels/step).  On dense GQA stacks it can crash the CUDA
    driver during attention backward, so ``'auto'`` only enables it for HyperStack
    models on CUDA and keeps ``'default'`` everywhere else.
    '''
    if mode != 'auto':
        return mode
    if device is not None and getattr(device, 'type', str(device)) != 'cuda':
        return 'default'
    if model is None:
        return 'default'
    has_hyperstack = False
    has_gqa = False
    for module in model.modules():
        name = type(module).__name__.lower()
        if 'hyperstack' in name:
            has_hyperstack = True
        if 'gqa' in name:
            has_gqa = True
    if has_hyperstack and not has_gqa:
        return 'reduce-overhead'
    return 'default'


def split_chunk_slices(size: int, chunks: int) -> List[slice]:
    '''Split ``[0, size)`` as evenly as possible into at most ``chunks`` slices (for gradient accumulation).'''
    chunks = max(1, min(int(chunks), int(size)))
    if chunks <= 1:
        return [slice(0, size)]
    bounds = [i * size // chunks for i in range(chunks + 1)]
    return [slice(bounds[i], bounds[i + 1]) for i in range(chunks)]


def slice_batch_value(value, chunk: slice, batch_size: int):
    '''Split model inputs along the batch dim (only when dim 0 equals ``batch_size``; shared constants pass through).'''
    if isinstance(value, torch.Tensor):
        if value.dim() > 0 and value.shape[0] == batch_size:
            return value[chunk]
        return value
    if isinstance(value, (list, tuple)):
        if len(value) == batch_size:
            return type(value)(slice_batch_value(v, chunk, batch_size) for v in value)
        return value
    if isinstance(value, dict):
        return {k: slice_batch_value(v, chunk, batch_size) for k, v in value.items()}
    return value


_ACCEPTED_KWARGS_UNSET = object()


def forward_accepted_kwargs(model) -> Optional[set]:
    '''Set of parameter names ``forward`` accepts; None when the signature takes ``**kwargs`` or is not inspectable (accept anything).

    Cached on the model instance: ``inspect.signature`` costs tens of microseconds and this sits on
    the hot path of every training step. ``forward``'s signature never changes during the instance lifetime,
    so the cache is safe; ``None`` (accept anything) is cached too.
    '''
    target = getattr(model, '_orig_mod', model)          # unwrap torch.compile
    cached = getattr(target, '_codon_accepted_kwargs', _ACCEPTED_KWARGS_UNSET)
    if cached is not _ACCEPTED_KWARGS_UNSET:
        return cached
    forward = getattr(target, 'forward', None)
    if forward is None:
        return None
    try:
        params = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return None
    accepted = None
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        accepted = set(params)
    try:
        target._codon_accepted_kwargs = accepted
    except (AttributeError, TypeError):
        pass
    return accepted


def select_model_kwargs(model, batch: Dict) -> Dict:
    '''Pick the fields ``forward`` actually accepts from a batch dict (renaming ``attention_mask`` -> ``mask``).

    This keeps text / custom models free of ``TypeError`` from multimodal fields,
    while multimodal models such as ``MotifChord`` receive images / audios / *_patch_indices / mask.
    '''
    accepted = forward_accepted_kwargs(model)
    picked: Dict = {}
    for key in MODEL_BATCH_KEYS:
        if key not in batch:
            continue
        name = MODEL_BATCH_ALIASES.get(key, key)
        if accepted is not None and name not in accepted and key not in accepted:
            continue
        picked[name] = batch[key]
    return picked


class PipelinePhase(Enum):
    INIT = auto()
    SETUP = auto()
    TRAINING = auto()
    EVALUATING = auto()
    FINISHED = auto()
    INTERRUPTED = auto()
    FAILED = auto()


@dataclass
class TrainState:
    '''Mutable training state, fully captured in checkpoints.'''
    global_step: int = 0
    epoch: int = 0
    best_metric: float = float('-inf')
    best_metric_name: Optional[str] = None
    phase: PipelinePhase = PipelinePhase.INIT
    interrupted: bool = False
    start_time: float = 0.0
    elapsed: float = 0.0

    def advance_step(self) -> int:
        self.global_step += 1
        return self.global_step


class MetricsTracker:
    '''
    Thread of named metrics with history + running averages.

    Naming convention: 'namespace/key' (e.g. 'loss/policy', 'reward/mean').
    Callbacks query via `get('reward/mean')` or `last('approx_kl')`.
    '''

    def __init__(self, maxlen: int = 10000):
        self._history: Dict[str, List[float]] = {}
        self._maxlen = maxlen

    def log(self, metrics: Dict[str, float]) -> None:
        for k, v in metrics.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            self._history.setdefault(k, []).append(float(v))
            if len(self._history[k]) > self._maxlen:
                self._history[k] = self._history[k][-self._maxlen:]

    def last(self, key: str, default: float = 0.0) -> float:
        h = self._history.get(key)
        return h[-1] if h else default

    def get(self, key: str) -> List[float]:
        return list(self._history.get(key, []))

    def running_avg(self, key: str, window: int = 100) -> float:
        h = self._history.get(key, [])
        w = h[-window:]
        return sum(w) / len(w) if w else 0.0

    def keys(self) -> List[str]:
        return sorted(self._history.keys())

    def snapshot(self, window: int = 100) -> Dict[str, float]:
        return {k: self.running_avg(k, window) for k in self.keys()}

    def dump_jsonl(self, path: str) -> None:
        n = max((len(v) for v in self._history.values()), default=0)
        keys = self.keys()
        with open(path, 'w', encoding='utf-8') as f:
            for i in range(n):
                row = {k: self._history[k][i] for k in keys if i < len(self._history[k])}
                f.write(json.dumps(row) + '\n')


_PIPELINE_REGISTRY: Dict[str, Type['BasicPipeline']] = {}


def register_pipeline(name: str):
    def decorator(cls):
        if name in _PIPELINE_REGISTRY:
            raise ValueError(f"pipeline '{name}' already registered")
        _PIPELINE_REGISTRY[name] = cls
        cls.__pipeline_name__ = name
        return cls
    return decorator


def build_pipeline(name: str, **kwargs) -> 'BasicPipeline':
    if name not in _PIPELINE_REGISTRY:
        raise KeyError(f"unknown pipeline '{name}'. Available: {sorted(_PIPELINE_REGISTRY)}")
    return _PIPELINE_REGISTRY[name](**kwargs)


class BasicPipeline(SafecodeMixin):
    '''
    Base class for all training pipelines.

    Contract for subclasses:
      REQUIRED
        - train_step(batch) -> Dict[str, float]   # one optimization iteration
        - state_payload() / load_state_payload()  # algorithm-specific checkpoint pieces
      OPTIONAL
        - setup() / teardown()
        - iterate_epochs(dataset) -> Iterator[List[Any]]   # default: shuffled epochs
        - evaluate(dataset) -> Dict[str, float]
        - optimizers() -> Dict[str, Optimizer]

    The base class owns: lifecycle, callbacks, metrics, checkpointing,
    gradient accumulation, AMP, grad clipping, interruption handling, seeding.
    '''

    # Version tag embedded in checkpoints for forward-compat
    __pipeline_version__: str = '1.0'

    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
        callbacks: Optional[List[Callback]] = None,
        seed: Optional[int] = None,
    ):
        self.device = torch.device(device) if device is not None else torch.device('cpu')
        self.state = TrainState()
        self.metrics = MetricsTracker()
        self.callbacks: List[Callback] = callbacks or []

        self.seed = seed
        if seed is not None:
            from codon.utils import seed_everything
            seed_everything(self.seed)

        self._setup_done = False
        self._ckpt_thread: Optional[threading.Thread] = None
        self._ckpt_error: Optional[BaseException] = None

    @property
    def name(self) -> str:
        return getattr(self, '__pipeline_name__', type(self).__name__)

    # Abstract interface

    @abstractmethod
    def train_step(self, batch: Any) -> Dict[str, float]:
        '''Execute one optimization iteration. Returns scalar metrics.'''
        ...

    @abstractmethod
    def state_payload(self) -> Dict[str, Any]:
        '''Algorithm-specific state to checkpoint (models, optimizers, etc.).'''
        ...

    @abstractmethod
    def load_state_payload(self, payload: Dict[str, Any]) -> None:
        '''Restore from state_payload().'''
        ...

    # Optional overridables

    def setup(self) -> None:
        '''Lazy initialization (device transfer, optimizer build, contract validation).'''

    def teardown(self) -> None:
        '''Release resources.'''

    def optimizers(self) -> Dict[str, Optimizer]:
        '''All optimizers — used for LR scheduling and checkpointing.'''
        return {}

    def iterate_epochs(self, dataset: List[Any]) -> Iterator[List[Any]]:
        '''Default epoch iterator: shuffle + yield batches.'''
        while True:
            data = list(dataset)
            random.shuffle(data)
            yield data

    def evaluate(self, dataset: Optional[List[Any]] = None) -> Dict[str, float]:
        '''Optional evaluation. Default: empty.'''
        return {}

    # Utility surface for subclasses

    def log(self, metrics: Dict[str, float]) -> None:
        self.metrics.log(metrics)

    def to_device(self, obj):
        '''Move tensors / modules / nested containers to self.device.'''
        if isinstance(obj, torch.Tensor):
            return obj.to(self.device)
        if isinstance(obj, nn.Module):
            return obj.to(self.device)
        if isinstance(obj, dict):
            return {k: self.to_device(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self.to_device(v) for v in obj)
        return obj

    def _amp_dtype(self):
        '''dtype for autocast / bf16 compute: follows the model weights (fp16/bf16), else bf16.

        Fused kernels such as RMSNorm require input and weight dtypes to match; autocasting an fp16/bf16
        model to another dtype only adds casts and falls back to slow kernels, so weights win.
        '''
        model = getattr(self, '_model', None)
        if model is not None:
            for param in model.parameters():
                if param.dtype in (torch.float16, torch.bfloat16):
                    return param.dtype
        return torch.bfloat16

    def _callback(self, hook: str, *args) -> None:
        for cb in self.callbacks:
            getattr(cb, hook)(self, *args)

    def _should_stop(self) -> bool:
        return any(
            getattr(cb, 'stop_requested', False) for cb in self.callbacks
        )

    # Checkpointing (atomic write; optional background serialisation)

    @staticmethod
    def _cpu_snapshot(value):
        '''Copy tensors to CPU memory for a background save so training can keep mutating the originals.'''
        if isinstance(value, torch.Tensor):
            return value.detach().to('cpu', copy=True)
        if isinstance(value, dict):
            return {k: BasicPipeline._cpu_snapshot(v) for k, v in value.items()}
        if isinstance(value, list):
            return [BasicPipeline._cpu_snapshot(v) for v in value]
        if isinstance(value, tuple):
            return tuple(BasicPipeline._cpu_snapshot(v) for v in value)
        return value

    def _write_checkpoint(self, payload, path: str) -> None:
        '''Atomic write: temp file then rename — never corrupt on a crash mid-save.'''
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                torch.save(payload, f)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._callback('on_checkpoint', path)

    def wait_checkpoint(self) -> None:
        '''Wait for an in-flight async checkpoint; re-raise any failure from the writer thread.'''
        thread = self._ckpt_thread
        if thread is not None:
            thread.join()
            self._ckpt_thread = None
        err = self._ckpt_error
        if err is not None:
            self._ckpt_error = None
            raise err

    def save_checkpoint(self, path: str, wait: bool = True) -> str:
        '''Save a checkpoint.

        ``wait=True`` (default) writes synchronously and preserves the previous API.
        ``wait=False`` snapshots the payload to CPU and serialises it in a background
        thread so the training loop is not stalled by ``torch.save``; call
        :meth:`wait_checkpoint` (or a subsequent synchronous save) to wait and collect
        errors.  Only one background save runs at a time.
        '''
        self.wait_checkpoint()
        payload = {
            '__pipeline__': self.name,
            '__version__': self.__pipeline_version__,
            'state': self.state.__dict__.copy(),
            'metrics': self.metrics.snapshot(),
            'callbacks': {i: cb.state_dict() for i, cb in enumerate(self.callbacks)},
            'payload': self.state_payload(),
        }
        if wait:
            self._write_checkpoint(payload, path)
            return path

        # Snapshot on the calling thread (parameters/optimizer state are about to change).
        snapshot = self._cpu_snapshot(payload)
        self._ckpt_error = None

        def _background_save():
            try:
                self._write_checkpoint(snapshot, path)
            except BaseException as exc:
                self._ckpt_error = exc

        self._ckpt_thread = threading.Thread(
            target=_background_save, daemon=True, name='codon-checkpoint')
        self._ckpt_thread.start()
        return path

    def load_checkpoint(self, path: str, strict: bool = True) -> None:
        self.wait_checkpoint()
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if strict and ckpt.get('__pipeline__') != self.name:
            raise ValueError(
                f"checkpoint pipeline {ckpt.get('__pipeline__')!r} "
                f"!= current {self.name!r}"
            )
        self.state.__dict__.update(ckpt['state'])
        self.state.phase = PipelinePhase.INIT
        self.load_state_payload(ckpt['payload'])
        for i, s in ckpt.get('callbacks', {}).items():
            idx = int(i)
            if 0 <= idx < len(self.callbacks):
                self.callbacks[idx].load_state_dict(s)

    def _exit_safety_save(self) -> None:
        '''exit_manager safety net: save last.pt once more on process exit (SIGTERM / crash).'''
        try:
            config = getattr(self, '_config', None)
            optimizer = getattr(self, '_optimizer', None)
            if optimizer is not None and config is not None:
                path = os.path.join(config.ckpt_dir, 'last.pt')
                self.save_checkpoint(path)
                print(f'[*] Exit safety checkpoint saved to {path}')
        except Exception as e:
            print(f'[!] Exit safety save failed: {e}')

    # Training loop (template method)

    def train(
        self,
        dataset: List[Any],
        num_epochs: int = 1,
        steps_per_epoch: Optional[int] = None,
        batch_fn: Optional[Callable[[List[Any]], Iterator[Any]]] = None,
        use_amp: bool = False,
        eval_every_epochs: Optional[int] = None,
        eval_dataset: Optional[List[Any]] = None,
        resume_from: Optional[str] = None,
        prefetch_batches: int = 0,
    ) -> Dict[str, float]:
        '''
        Run the full training loop.

        Args:
            dataset: Training data (interpretation is subclass-defined).
            num_epochs: Epoch budget.
            steps_per_epoch: Cap steps per epoch (None = dataset length).
            batch_fn: Optional batcher; default treats dataset items as batches.
            use_amp: Enable torch autocast.
            eval_every_epochs: Run evaluate() + on_evaluate every N epochs.
            resume_from: Checkpoint path to restore before training.
            prefetch_batches: If > 0, batches are produced by a background thread with
                this queue depth (pinned CPU tensors on CUDA) to overlap data work
                with training.  0 keeps the synchronous in-line loop.

        Gradient accumulation and clipping belong to the pipeline's train_step
        (e.g. PretrainConfig / SFTConfig own the clip norm); the base loop runs
        exactly one optimizer iteration per `train_step` call.
        '''
        # --- Resume ---
        if resume_from is not None:
            self.load_checkpoint(resume_from)
            print(f"Resumed from {resume_from}: step={self.state.global_step}, "
                  f"epoch={self.state.epoch}")

        # --- Setup (idempotent) ---
        if not self._setup_done:
            self.setup()
            self._setup_done = True

        self.state.phase = PipelinePhase.TRAINING
        self.state.start_time = time.time() - self.state.elapsed
        self._callback('on_train_start')

        amp_ctx = torch.autocast(
            device_type=self.device.type,
            dtype=self._amp_dtype(),
            enabled=use_amp and self.device.type != 'cpu',
        )

        stop = False
        try:
            epoch_iter = self.iterate_epochs(dataset)
            while self.state.epoch < num_epochs and not stop:
                self._callback('on_epoch_start')
                data = next(epoch_iter)

                batches = (batch_fn(data) if batch_fn else iter(data))
                prefetcher = None
                if prefetch_batches and prefetch_batches > 0:
                    prefetcher = _BatchPrefetcher(
                        batches, prefetch_batches,
                        pin_memory=(self.device.type == 'cuda'),
                    )
                    batches = prefetcher
                step_in_epoch = 0

                try:
                    for batch in batches:
                        if steps_per_epoch is not None and step_in_epoch >= steps_per_epoch:
                            break

                        # --- One optimization iteration ---
                        with amp_ctx:
                            step_metrics = self.train_step(batch)
                        # Subclass handles its own backward/step; base only tracks
                        self.log(step_metrics)
                        self.state.advance_step()
                        step_in_epoch += 1
                        self._callback('on_step_end', step_metrics)

                        if self._should_stop():
                            stop = True
                            break
                finally:
                    if prefetcher is not None:
                        prefetcher.close()

                self.state.epoch += 1
                self._callback('on_epoch_end')

                if eval_every_epochs and eval_dataset is not None:
                    if self.state.epoch % eval_every_epochs == 0:
                        self.state.phase = PipelinePhase.EVALUATING
                        try:
                            eval_metrics = self.evaluate(eval_dataset)
                        finally:
                            # restore the training phase: even when evaluate raises, stay in TRAINING so
                            # callbacks / on_train_end never observe a stale EVALUATING.
                            self.state.phase = PipelinePhase.TRAINING
                        self._track_best(eval_metrics)
                        self.log(eval_metrics)
                        self._callback('on_evaluate', eval_metrics)

                if self._should_stop():
                    stop = True

        except KeyboardInterrupt:
            self.state.interrupted = True
            self.state.phase = PipelinePhase.INTERRUPTED
            self.state.elapsed = time.time() - self.state.start_time
            print(f'\nInterrupted at step {self.state.global_step}. Saving emergency checkpoint...')
            self._callback('on_interrupt')

        else:
            self.state.phase = PipelinePhase.FINISHED

        finally:
            self.state.elapsed = time.time() - self.state.start_time
            try:
                self.wait_checkpoint()
            finally:
                try:
                    self._callback('on_train_end')
                finally:
                    self.teardown()

        return self.metrics.snapshot()

    def _track_best(self, eval_metrics: Dict[str, float]) -> None:
        '''Update best_metric from eval metrics (max of all keys if unset).'''
        if not eval_metrics:
            return
        name = self.state.best_metric_name
        if name is None or name not in eval_metrics:
            name = max(eval_metrics, key=lambda k: eval_metrics[k])
            self.state.best_metric_name = name
        cur = eval_metrics[name]
        if cur > self.state.best_metric:
            self.state.best_metric = cur

    # Context manager

    def __enter__(self) -> 'BasicPipeline':
        if not self._setup_done:
            self.setup()
            self._setup_done = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.teardown()

    def __repr__(self) -> str:
        return (
            f'{self.name}(device={self.device}, step={self.state.global_step}, '
            f'epoch={self.state.epoch}, phase={self.state.phase.name})'
        )
