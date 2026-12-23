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


# ---------------------------------------------------------------------------
# Auto training defaults (None = let the pipeline decide from model / device)
# ---------------------------------------------------------------------------

#: Enable chunked cross entropy when the full [tokens, vocab] logits would exceed this.
_AUTO_CE_TARGET_LOGIT_BYTES = 32 * 1024 ** 2
#: Target logits bytes per CE chunk.
_AUTO_CE_CHUNK_TARGET_BYTES = 16 * 1024 ** 2
#: Rough activation factor (attn + mlp intermediates) per token / hidden dim / layer.
_AUTO_ACTIVATION_FACTOR = 12
#: Rough bytes per parameter for weights + grads + optimizer states (bf16 weights + fp32 master/Adam).
_AUTO_TRAIN_BYTES_PER_PARAM = 16
#: Activate checkpointing when estimated training memory exceeds this share of free GPU memory.
_AUTO_CHECKPOINT_MEMORY_FRACTION = 0.85


def _first_positive_int(sources, names) -> int:
    for source in sources:
        if source is None:
            continue
        for name in names:
            value = getattr(source, name, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return int(value)
    return 0


def model_geometry(model) -> Dict[str, int]:
    '''Best-effort ``{"layers", "hidden", "vocab", "seq_len"}`` guess from a model's config/attributes.

    Used only by the auto training defaults; any missing field is 0 and callers fall
    back to conservative behaviour (no auto-enable). Never raises on exotic models.
    '''
    geometry = {'layers': 0, 'hidden': 0, 'vocab': 0, 'seq_len': 0}
    if model is None:
        return geometry
    sources = [model]
    for attr in ('config', 'cfg', 'args'):
        cfg = getattr(model, attr, None)
        if cfg is not None and cfg is not model:
            sources.insert(0, cfg)

    layers = _first_positive_int(sources, (
        'num_layers', 'num_hidden_layers', 'n_layers', 'n_layer', 'num_blocks', 'depth'))
    if not layers:
        best = 0
        for name, module in model.named_modules():
            leaf = name.rsplit('.', 1)[-1]
            if isinstance(module, nn.ModuleList) and leaf in (
                    'layers', 'blocks', 'h', 'decoder', 'decoder_layers',
                    'decoder_blocks', 'encoder', 'encoder_layers',
                    'transformer_blocks'):
                best = max(best, len(module))
        layers = best

    hidden = _first_positive_int(sources, (
        'model_dim', 'hidden_size', 'd_model', 'n_embd', 'dim', 'embed_dim'))
    vocab = _first_positive_int(sources, ('vocab_size', 'vocab', 'n_vocab'))
    seq_len = _first_positive_int(sources, (
        'target_context', 'max_position_embeddings', 'n_positions', 'max_seq_len',
        'context_length', 'seq_len', 'block_size'))
    geometry.update(layers=layers, hidden=hidden, vocab=vocab, seq_len=seq_len or 2048)
    return geometry


def resolve_gradient_checkpointing(value, model=None, device=None,
                                   batch_size: int = 1, seq_len: Optional[int] = None) -> bool:
    '''Resolve ``gradient_checkpointing``: explicit bool wins, ``None`` = auto.

    Auto enables recomputation only on CUDA and only when a rough training-memory
    estimate (parameters + grads + optimizer states + activation heuristics) exceeds
    ``_AUTO_CHECKPOINT_MEMORY_FRACTION`` of currently free GPU memory. Tiny models and
    CPU runs keep checkpointing off (it costs time and saves nothing there).
    '''
    if value is not None:
        return bool(value)
    if model is None or device is None:
        return False
    try:
        dev = torch.device(device)
    except Exception:
        return False
    if dev.type != 'cuda':
        return False
    try:
        free_bytes, _ = torch.cuda.mem_get_info(dev)
    except Exception:
        return False
    geometry = model_geometry(model)
    layers, hidden = geometry['layers'], geometry['hidden']
    if layers <= 0 or hidden <= 0:
        return False
    seq = int(seq_len or geometry['seq_len'] or 2048)
    batch = max(1, int(batch_size or 1))
    param_bytes = sum(p.numel() for p in model.parameters()) * _AUTO_TRAIN_BYTES_PER_PARAM
    activation_bytes = batch * seq * hidden * layers * 2 * _AUTO_ACTIVATION_FACTOR
    return (param_bytes + activation_bytes) > free_bytes * _AUTO_CHECKPOINT_MEMORY_FRACTION


def resolve_ce_chunk_size(value, model=None, batch_size: int = 1,
                          seq_len: Optional[int] = None) -> int:
    '''Resolve ``ce_chunk_size``: explicit ``0`` disables, ``None`` = auto.

    Auto keeps the unchunked fast path for small vocab/sequence (e.g. tests, small
    models) and returns a chunk so each chunk's logits stay around
    ``_AUTO_CE_CHUNK_TARGET_BYTES`` once the full logits would exceed
    ``_AUTO_CE_TARGET_LOGIT_BYTES`` (large vocab or long context).
    '''
    if value is not None:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0
    if model is None:
        return 0
    geometry = model_geometry(model)
    vocab = geometry['vocab']
    if vocab <= 0:
        return 0
    seq = int(seq_len or geometry['seq_len'] or 2048)
    batch = max(1, int(batch_size or 1))
    logits_bytes = batch * seq * vocab * 2
    if logits_bytes <= _AUTO_CE_TARGET_LOGIT_BYTES:
        return 0
    return int(max(1, _AUTO_CE_CHUNK_TARGET_BYTES // max(1, vocab * 2)))


def supports_fused_linear_ce(model) -> bool:
    '''Whether ``model`` can skip its LM projection and expose pre-projection hidden states.

    Requires ``forward(..., return_last_hidden=True)`` and a ``proj_out`` linear
    layer whose ``weight`` (and optional ``bias``) builds the LM logits.
    '''
    if model is None:
        return False
    proj = getattr(model, 'proj_out', None)
    if proj is None or getattr(proj, 'weight', None) is None:
        return False
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False
    return 'return_last_hidden' in params


def resolve_fused_linear_ce(value, model=None, device=None) -> bool:
    '''Resolve ``fused_linear_ce``: explicit bool wins, ``None`` = auto.

    Auto is on for CUDA training on a model that supports returning pre-projection
    hidden states; CPU/eager tests keep the plain logits path unless explicitly
    enabled.  Explicit ``True`` on an unsupported model raises ValueError.
    '''
    supported = supports_fused_linear_ce(model)
    if value is not None:
        enabled = bool(value)
        if enabled and not supported:
            raise ValueError(
                'fused_linear_ce=True requires a model with proj_out and '
                'forward(..., return_last_hidden=True)')
        return enabled
    if not supported:
        return False
    if device is None:
        device = getattr(model, 'device', None)
    if device is None:
        return False
    try:
        return torch.device(device).type == 'cuda'
    except (TypeError, RuntimeError):
        return False


def resolve_prefetch_batches(value, device=None) -> int:
    '''Resolve ``prefetch_batches``: explicit int wins, ``None`` = auto (2 on CUDA, else 0).'''
    if value is not None:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0
    if device is not None:
        try:
            if torch.device(device).type == 'cuda':
                return 2
        except Exception:
            pass
    return 0


def _torch_supports_compile_train() -> bool:
    '''Whether whole-layer ``torch.compile`` training is expected to work on this build.'''
    if not hasattr(torch, 'compile') or not torch.cuda.is_available():
        return False
    if getattr(torch.version, 'hip', None):
        return False
    try:
        major, minor = (int(p) for p in torch.__version__.split('+')[0].split('.')[:2])
        return (major, minor) >= (2, 4)
    except Exception:
        return False


def enable_auto_kda_compile(model) -> Dict[str, int]:
    '''Enable KDA layer compilation flags that were left at ``None`` (auto).

    Called by the training pipelines only when ``compile_mode='auto'`` and no
    whole-model / whole-step ``torch.compile`` is active (to avoid nested compilation).
    Explicit True/False flags are never modified. ``compile_train`` additionally
    requires a torch build with CUDA support for compiled training.
    '''
    forward_enabled = 0
    train_enabled = 0
    train_ok = _torch_supports_compile_train()
    for module in model.modules():
        if not hasattr(module, '_layer_compiled') or not hasattr(module, '_forward_eager'):
            continue
        if getattr(module, 'compile_forward', None) is None:
            module.compile_forward = True
            forward_enabled += 1
        if getattr(module, 'compile_train', None) is None and train_ok:
            module.compile_train = True
            train_enabled += 1
    return {'compile_forward': forward_enabled, 'compile_train': train_enabled}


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

    @staticmethod
    def _is_scalar_tensor(v: Any) -> bool:
        return isinstance(v, torch.Tensor) and v.numel() == 1 and not v.is_complex()

    @staticmethod
    def _to_float(v: Any) -> float:
        if isinstance(v, torch.Tensor):
            return float(v.detach().reshape(()).item())
        return float(v)

    def log(self, metrics: Dict[str, float]) -> None:
        for k, v in metrics.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                stored: Any = float(v)
            elif self._is_scalar_tensor(v):
                # Keep the device scalar (detached). No host sync here: the
                # value is only materialised by queries (last/get/avg/snapshot)
                # or by the progress bar on its refresh cadence.
                stored = v.detach()
            else:
                continue
            self._history.setdefault(k, []).append(stored)
            if len(self._history[k]) > self._maxlen:
                self._history[k] = self._history[k][-self._maxlen:]

    def last(self, key: str, default: float = 0.0) -> float:
        h = self._history.get(key)
        return self._to_float(h[-1]) if h else default

    def get(self, key: str) -> List[float]:
        return [self._to_float(v) for v in self._history.get(key, [])]

    def running_avg(self, key: str, window: int = 100) -> float:
        h = self._history.get(key, [])
        w = h[-window:]
        if not w:
            return 0.0
        if all(isinstance(v, (int, float)) for v in w):
            return sum(w) / len(w)
        return self._window_mean(w)

    @staticmethod
    def _window_mean(values: List[Any]) -> float:
        '''Mean of a window that may hold device scalars, using one host sync.'''
        device = next((v.device for v in values if isinstance(v, torch.Tensor)), None)
        if device is None:
            return sum(values) / len(values)
        parts = [
            v.to(device=device, dtype=torch.float64) if isinstance(v, torch.Tensor)
            else torch.tensor(float(v), device=device, dtype=torch.float64)
            for v in values
        ]
        return float(torch.stack(parts).mean().item())

    def keys(self) -> List[str]:
        return sorted(self._history.keys())

    def snapshot(self, window: int = 100) -> Dict[str, float]:
        # Collect every window on its device, then copy the means to the host
        # once, so snapshotting does not cost one sync per metric.
        keys = self.keys()
        if not keys:
            return {}
        pending: Dict[str, Any] = {}
        device = None
        result: Dict[str, float] = {}
        for k in keys:
            w = self._history.get(k, [])[-window:]
            if not w:
                result[k] = 0.0
            elif all(isinstance(v, (int, float)) for v in w):
                result[k] = sum(w) / len(w)
            else:
                pending[k] = w
                if device is None:
                    device = next((v.device for v in w if isinstance(v, torch.Tensor)), None)
        if pending:
            if device is None:
                for k, w in pending.items():
                    result[k] = sum(w) / len(w)
            else:
                means = []
                names = []
                for k, w in pending.items():
                    parts = [
                        v.to(device=device, dtype=torch.float64) if isinstance(v, torch.Tensor)
                        else torch.tensor(float(v), device=device, dtype=torch.float64)
                        for v in w
                    ]
                    means.append(torch.stack(parts).mean())
                    names.append(k)
                values = torch.stack(means).cpu().tolist()
                for k, v in zip(names, values):
                    result[k] = float(v)
        return result

    def dump_jsonl(self, path: str) -> None:
        n = max((len(v) for v in self._history.values()), default=0)
        keys = self.keys()
        with open(path, 'w', encoding='utf-8') as f:
            for i in range(n):
                row = {k: self._to_float(self._history[k][i])
                       for k in keys if i < len(self._history[k])}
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


# Streaming sharded checkpoint helpers.
#
# A streaming checkpoint is a directory containing ``meta.pt`` (pipeline metadata
# plus a template in which every tensor is replaced by a small reference tuple)
# and one or more ``shard-<generation>-<n>.pt`` files holding the CPU-copied
# tensors.  Tensors are copied and written in bounded groups, so the peak CPU
# memory is one shard (x the small queue window) instead of the whole state
# payload, and the previous generation's shards stay valid until ``meta.pt`` is
# atomically replaced.
_STREAM_TENSOR_REF = '__codon_tensor_ref__'
_STREAM_META_FILE = 'meta.pt'
_DEFAULT_STREAM_SHARD_BYTES = 64 * 1024 * 1024
_STREAM_ASYNC_QUEUE_DEPTH = 2


def _flatten_stream_payload(value, entries):
    if isinstance(value, torch.Tensor):
        ref = str(len(entries))
        entries.append((ref, value))
        return (_STREAM_TENSOR_REF, ref)
    if isinstance(value, dict):
        return {k: _flatten_stream_payload(v, entries) for k, v in value.items()}
    if isinstance(value, list):
        return [_flatten_stream_payload(v, entries) for v in value]
    if isinstance(value, tuple):
        return tuple(_flatten_stream_payload(v, entries) for v in value)
    return value


def _unflatten_stream_payload(value, tensors):
    if (isinstance(value, tuple) and len(value) == 2
            and value[0] == _STREAM_TENSOR_REF):
        return tensors[value[1]]
    if isinstance(value, dict):
        return {k: _unflatten_stream_payload(v, tensors) for k, v in value.items()}
    if isinstance(value, list):
        return [_unflatten_stream_payload(v, tensors) for v in value]
    if isinstance(value, tuple):
        return tuple(_unflatten_stream_payload(v, tensors) for v in value)
    return value


def _iter_stream_tensor_groups(entries, shard_bytes):
    group = []
    size = 0
    for ref, tensor in entries:
        nbytes = max(1, int(tensor.numel())) * int(tensor.element_size())
        if group and size + nbytes > shard_bytes:
            yield group
            group = []
            size = 0
        group.append((ref, tensor))
        size += nbytes
    if group:
        yield group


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

    def _checkpoint_rank_sharded(self) -> bool:
        '''Whether checkpoints must be written per rank (ZeRO-1 rank-local optimizer state).'''
        cfg = getattr(self, '_config', None)
        if cfg is None:
            cfg = getattr(self, 'config', None)
        if cfg is None or not getattr(cfg, 'distributed_optimizer', False):
            return False
        from codon.pipeline.parallel import distributed_rank_world
        return distributed_rank_world()[1] > 1

    def _rank_checkpoint_path(self, path: str) -> str:
        if not self._checkpoint_rank_sharded():
            return path
        from codon.pipeline.parallel import distributed_rank_world, rank_checkpoint_path
        rank, _ = distributed_rank_world()
        return rank_checkpoint_path(path, rank, True)

    def _resolve_checkpoint_path(self, path: str) -> str:
        if not self._checkpoint_rank_sharded():
            return path
        from codon.pipeline.parallel import distributed_rank_world, resolve_checkpoint_path
        rank, _ = distributed_rank_world()
        return resolve_checkpoint_path(
            path, rank, sharded=True, require_rank_file=True)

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

    def save_checkpoint(self, path: str, wait: bool = True, *,
                        stream_shards: bool = False,
                        shard_bytes: int = _DEFAULT_STREAM_SHARD_BYTES) -> str:
        '''Save a checkpoint.

        ``wait=True`` (default) writes synchronously and preserves the previous API.
        ``wait=False`` snapshots the payload to CPU and serialises it in a background
        thread so the training loop is not stalled by ``torch.save``; call
        :meth:`wait_checkpoint` (or a subsequent synchronous save) to wait and collect
        errors.  Only one background save runs at a time.

        ``stream_shards=True`` writes a directory at ``path`` instead of a single
        file: tensors are flattened into small CPU groups (``shard_bytes`` budget
        each) and streamed to ``shard-<generation>-<n>.pt`` files with
        ``meta.pt`` swapped in last.  With ``wait=False`` the caller thread
        still performs the per-shard D2H snapshots (so later in-place
        mutations cannot corrupt the checkpoint) while a background thread
        writes completed shards through a bounded queue, keeping only ~2 shards
        of CPU snapshot live on top of the current one.
        '''
        self.wait_checkpoint()
        path = self._rank_checkpoint_path(path)
        payload = {
            '__pipeline__': self.name,
            '__version__': self.__pipeline_version__,
            'state': self.state.__dict__.copy(),
            'metrics': self.metrics.snapshot(),
            'callbacks': {i: cb.state_dict() for i, cb in enumerate(self.callbacks)},
            'payload': self.state_payload(),
        }
        if stream_shards:
            return self._save_stream_checkpoint(
                payload, path, wait=wait, shard_bytes=shard_bytes)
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

    @staticmethod
    def _snapshot_tensor_group(group):
        return {ref: BasicPipeline._cpu_snapshot(t) for ref, t in group}

    def _finalize_stream_checkpoint(self, path, template, shard_names, generation):
        meta = {
            '__stream_shards__': 1,
            'generation': generation,
            'shards': list(shard_names),
            'template': template,
        }
        meta_path = os.path.join(path, _STREAM_META_FILE)
        fd, tmp = tempfile.mkstemp(dir=path, suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                torch.save(meta, f)
            os.replace(tmp, meta_path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        keep = set(shard_names)
        for name in os.listdir(path):
            if (name.startswith('shard-') and name.endswith('.pt')
                    and name not in keep):
                try:
                    os.remove(os.path.join(path, name))
                except OSError:
                    pass
        self._callback('on_checkpoint', path)

    def _save_stream_checkpoint(self, payload, path, *, wait, shard_bytes):
        import uuid
        budget = int(shard_bytes) if shard_bytes else _DEFAULT_STREAM_SHARD_BYTES
        budget = max(1, budget)
        if os.path.exists(path) and not os.path.isdir(path):
            raise FileExistsError(
                f'stream_shards=True needs a directory, but {path!r} is an existing file')
        os.makedirs(path, exist_ok=True)
        entries = []
        template = _flatten_stream_payload(payload, entries)
        groups = list(_iter_stream_tensor_groups(entries, budget))
        generation = uuid.uuid4().hex[:12]
        shard_names = [
            f'shard-{generation}-{i:06d}.pt' for i in range(len(groups))]

        if wait:
            for name, group in zip(shard_names, groups):
                torch.save(
                    self._snapshot_tensor_group(group), os.path.join(path, name))
            self._finalize_stream_checkpoint(
                path, template, shard_names, generation)
            return path

        self._ckpt_error = None
        work: 'queue.Queue' = queue.Queue(maxsize=_STREAM_ASYNC_QUEUE_DEPTH)

        def _writer():
            error = None
            try:
                while True:
                    item = work.get()
                    if item is None:
                        break
                    if error is not None:
                        # Drain so the producer can never block on a full queue.
                        continue
                    idx, cpu_group = item
                    try:
                        torch.save(
                            cpu_group,
                            os.path.join(path, shard_names[idx]))
                    except BaseException as exc:
                        error = exc
                if error is None:
                    self._finalize_stream_checkpoint(
                        path, template, shard_names, generation)
            except BaseException as exc:
                error = exc
            finally:
                if error is not None:
                    self._ckpt_error = error

        writer = threading.Thread(
            target=_writer, daemon=True, name='codon-checkpoint')
        writer.start()
        try:
            for idx, group in enumerate(groups):
                if self._ckpt_error is not None:
                    break
                work.put((idx, self._snapshot_tensor_group(group)))
        finally:
            work.put(None)
        self._ckpt_thread = writer
        return path

    def _load_stream_checkpoint(self, path):
        meta_path = os.path.join(path, _STREAM_META_FILE)
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f'{path!r} is a directory but has no {_STREAM_META_FILE}')
        meta = torch.load(meta_path, map_location=self.device, weights_only=False)
        if not isinstance(meta, dict) or '__stream_shards__' not in meta:
            raise ValueError(f'{path!r} is not a streaming sharded checkpoint')
        tensors = {}
        for name in meta.get('shards', []):
            part = torch.load(
                os.path.join(path, name), map_location=self.device,
                weights_only=False)
            tensors.update(part)
        return _unflatten_stream_payload(meta['template'], tensors)

    def load_checkpoint(self, path: str, strict: bool = True) -> None:
        self.wait_checkpoint()
        path = self._resolve_checkpoint_path(path)
        if os.path.isdir(path):
            ckpt = self._load_stream_checkpoint(path)
        else:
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
                written = self.save_checkpoint(
                    path, stream_shards=bool(getattr(config, 'stream_shards', False)))
                print(f'[*] Exit safety checkpoint saved to {written or path}')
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
