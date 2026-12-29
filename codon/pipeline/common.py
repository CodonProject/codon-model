from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple
import torch
import math

from torch.utils.data import DataLoader, IterableDataset

from codon.config import BasicConfig
from codon.pipeline.base import BasicPipeline, resolve_compile_mode
from codon.pipeline.callbacks import AutoCheckpoint, ProgressBar

import contextlib


def config_value_to_plain(value: Any) -> Any:
    '''Convert BasicConfig nodes produced by the codon config system back to plain containers.'''
    if isinstance(value, BasicConfig):
        return config_value_to_plain(value.to_dict())
    if isinstance(value, dict):
        return {k: config_value_to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [config_value_to_plain(v) for v in value]
    if isinstance(value, tuple):
        return tuple(config_value_to_plain(v) for v in value)
    return value


class ModelEMA:
    '''Exponential moving average of floating point model parameters and buffers.'''

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self._capture = 0
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point():
                self.shadow[name] = tensor.detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self._capture += 1
        decay = min(self.decay, (1.0 + self._capture) / (10.0 + self._capture))
        for name, tensor in model.state_dict().items():
            if name not in self.shadow:
                continue
            if not tensor.is_floating_point():
                continue
            shadow = self.shadow[name]
            shadow.mul_(decay).add_(tensor.detach().to(device=shadow.device, dtype=shadow.dtype), alpha=1.0 - decay)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> None:
        state = model.state_dict()
        for name, shadow in self.shadow.items():
            if name in state:
                state[name].copy_(shadow.to(device=state[name].device, dtype=state[name].dtype))

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.shadow.items()}

    @torch.no_grad()
    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        for name, value in state_dict.items():
            if name not in self.shadow:
                continue
            target = self.shadow[name]
            target.copy_(value.to(device=target.device, dtype=target.dtype))


class WarmupCosineSchedule(torch.optim.lr_scheduler.LambdaLR):
    '''Linear warmup followed by cosine decay to ``min_lr_ratio * base_lr``.'''

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = max(0, int(warmup_steps))
        self.total_steps = max(1, int(total_steps))
        self.min_lr_ratio = float(min_lr_ratio)
        super().__init__(optimizer, lr_lambda=self._lr_lambda, last_epoch=last_epoch)

    def _lr_lambda(self, epoch: int) -> float:
        step = epoch + 1
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return float(step) / float(self.warmup_steps)
        denominator = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, float(max(0, step - self.warmup_steps)) / float(denominator))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


class TaskPipelineBase(BasicPipeline):
    '''Shared lifecycle/optimizer/EMA/checkpoint plumbing for training pipelines.'''

    def __init__(self, config: Any, callbacks: Optional[List[Any]] = None, seed: Optional[int] = None) -> None:
        self.config = config
        callbacks = list(callbacks) if callbacks else []
        device = getattr(config, 'device', None)
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        super().__init__(device=device, callbacks=callbacks, seed=getattr(config, 'seed', None))
        self._model: Optional[torch.nn.Module] = None
        self._compiled_model: Optional[torch.nn.Module] = None
        self._optimizers: Dict[str, torch.optim.Optimizer] = {}
        self._schedulers: Dict[str, Optional[torch.optim.lr_scheduler.LRScheduler]] = {}
        self._ema: Optional[ModelEMA] = None
        self._pending_payload: Optional[Dict[str, Any]] = None
        self._estimated_steps: int = 0

        if getattr(config, 'use_progress', True):
            self.callbacks.append(ProgressBar(self))
        every_steps = int(getattr(config, 'save_every_steps', 0) or 0)
        if every_steps > 0:
            self.callbacks.append(
                AutoCheckpoint(
                    self,
                    directory=getattr(config, 'ckpt_dir', './ckpt'),
                    every_steps=every_steps,
                    keep_last=int(getattr(config, 'keep_last', 3) or 3),
                    stream_shards=bool(getattr(config, 'stream_shards', False)),
                )
            )

    @property
    def model(self) -> torch.nn.Module:
        if self._compiled_model is not None:
            return self._compiled_model
        if self._model is None:
            raise RuntimeError('pipeline model has not been assigned')
        return self._model

    @property
    def total_steps(self) -> int:
        max_steps = getattr(self.config, 'max_steps', None)
        if max_steps is not None:
            return int(max_steps)
        return int(self._estimated_steps)

    @property
    def current_lr(self) -> float:
        if self._schedulers:
            scheduler = next(iter(self._schedulers.values()))
            if scheduler is not None:
                return float(scheduler.get_last_lr()[0])
        if self._optimizers:
            optimizer = next(iter(self._optimizers.values()))
            if optimizer.param_groups:
                return float(optimizer.param_groups[0]['lr'])
        return float(getattr(self.config, 'learning_rate', 0.0))

    def optimizers(self) -> Dict[str, torch.optim.Optimizer]:
        return self._optimizers

    def setup(self) -> None:
        if self._setup_done:
            return
        if self._model is None:
            raise ValueError(f'{type(self).__name__} requires a model before setup()')
        self._model = self._model.to(self.device)
        self._compiled_model = None
        if getattr(self.config, 'compiled', False):
            mode = resolve_compile_mode(getattr(self.config, 'compile_mode', 'default'), model=self._model, device=self.device)
            self._compiled_model = torch.compile(self._model, dynamic=True, mode=mode)
        self._prepare_setup()
        self._optimizers, self._schedulers = self._build_optimizers()
        if getattr(self.config, 'use_ema', False):
            self._ema = ModelEMA(self._model, decay=float(getattr(self.config, 'ema_decay', 0.999)))
        if self._pending_payload is not None:
            payload = self._pending_payload
            self._pending_payload = None
            self._apply_payload(payload)
        self._setup_done = True

    def _prepare_setup(self) -> None:
        '''Subclass hook: move auxiliary modules (discriminator, frozen encoders) to device.'''

    def _build_optimizers(self) -> Tuple[Dict[str, torch.optim.Optimizer], Dict[str, Optional[torch.optim.lr_scheduler.LRScheduler]]]:
        raise NotImplementedError

    def _make_adamw(self, named_params: Iterable[Tuple[str, torch.nn.Parameter]]) -> torch.optim.AdamW:
        decay: List[torch.nn.Parameter] = []
        no_decay: List[torch.nn.Parameter] = []
        for name, parameter in named_params:
            if not parameter.requires_grad:
                continue
            lowered = name.lower()
            if parameter.ndim <= 1 or lowered.endswith('.bias') or 'norm' in lowered:
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        groups = []
        if decay:
            groups.append({'params': decay, 'weight_decay': float(self.config.weight_decay)})
        if no_decay:
            groups.append({'params': no_decay, 'weight_decay': 0.0})
        if not groups:
            raise ValueError('no trainable parameters were found for the optimizer')
        return torch.optim.AdamW(
            groups,
            lr=float(self.config.learning_rate),
            betas=(float(self.config.beta1), float(self.config.beta2)),
            eps=float(self.config.eps),
        )

    def _make_scheduler(self, optimizer: torch.optim.Optimizer) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
        max_steps = getattr(self.config, 'max_steps', None)
        if max_steps is None:
            return None
        max_steps = max(1, int(max_steps))
        warmup = getattr(self.config, 'warmup_steps', None)
        if warmup is None:
            warmup = max(1, int(round(0.05 * max_steps)))
        return WarmupCosineSchedule(
            optimizer,
            warmup_steps=int(warmup),
            total_steps=max_steps,
            min_lr_ratio=float(getattr(self.config, 'min_lr_ratio', 0.1)),
        )

    def _step_schedulers(self) -> None:
        for scheduler in self._schedulers.values():
            if scheduler is not None:
                scheduler.step()

    def _clip_gradients(self, parameters) -> None:
        max_norm = float(getattr(self.config, 'grad_clip_norm', 0.0) or 0.0)
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(list(parameters), max_norm)

    def _update_ema(self) -> None:
        if self._ema is not None:
            self._ema.update(self._model)

    @contextlib.contextmanager
    def _ema_context(self, use_ema: bool = True):
        model = self._model
        if model is None or self._ema is None or not use_ema:
            yield
            return
        was_training = model.training
        state = model.state_dict()
        backup = {name: state[name].detach().clone() for name in self._ema.shadow if name in state}
        model.eval()
        self._ema.apply_to(model)
        try:
            yield
        finally:
            state = model.state_dict()
            for name, value in backup.items():
                if name in state:
                    state[name].copy_(value.to(device=state[name].device, dtype=state[name].dtype))
            model.train(was_training)

    def _make_loader(self, dataset: Any, shuffle: bool = False):
        if isinstance(dataset, DataLoader):
            return dataset
        if isinstance(dataset, torch.utils.data.Dataset):
            num_workers = int(getattr(self.config, 'num_workers', 0) or 0)
            if isinstance(dataset, IterableDataset):
                shuffle = False
            persistent_workers = (
                bool(getattr(self.config, 'persistent_workers', True))
                and num_workers > 0
            )
            prefetch_factor = None
            if num_workers > 0:
                prefetch_factor = int(getattr(self.config, 'prefetch_factor', 2) or 2)
                if prefetch_factor <= 0:
                    prefetch_factor = 2
            return DataLoader(
                dataset,
                batch_size=int(getattr(self.config, 'batch_size', 1) or 1),
                shuffle=shuffle,
                num_workers=num_workers,
                collate_fn=getattr(self, '_collate_fn', None),
                pin_memory=(self.device.type == 'cuda'),
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            )
        return dataset

    def _iter_batches(self, dataset: Any, shuffle: bool = False) -> Iterator[Any]:
        loader = self._make_loader(dataset, shuffle=shuffle)
        return iter(loader)

    def iterate_epochs(self, dataset: Any) -> Iterator[Iterator[Any]]:
        if isinstance(dataset, DataLoader):
            while True:
                yield dataset
        elif isinstance(dataset, torch.utils.data.Dataset):
            # Reuse one loader across epochs so persistent workers are kept
            # alive instead of paying worker startup cost every epoch.
            loader = self._make_loader(dataset, shuffle=True)
            while True:
                yield loader
        else:
            while True:
                yield dataset

    def _estimate_total_steps(self, dataset: Any, num_epochs: int, steps_per_epoch: Optional[int]) -> int:
        try:
            if isinstance(dataset, DataLoader):
                batches = len(dataset)
            elif isinstance(dataset, torch.utils.data.Dataset):
                batches = math.ceil(len(dataset) / max(1, int(getattr(self.config, 'batch_size', 1) or 1)))
            else:
                batches = 0
        except TypeError:
            batches = 0
        if steps_per_epoch is not None:
            batches = min(batches, int(steps_per_epoch)) if batches else int(steps_per_epoch)
        return int(batches * max(0, int(num_epochs)))

    def train(
        self,
        dataset: Any,
        num_epochs: int = 1,
        steps_per_epoch: Optional[int] = None,
        batch_fn: Optional[Any] = None,
        use_amp: bool = False,
        eval_every_epochs: Optional[int] = None,
        eval_dataset: Any = None,
        resume_from: Optional[str] = None,
        prefetch_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        if prefetch_batches is None:
            prefetch_batches = int(getattr(self.config, 'prefetch_batches', 0) or 0)
        if self._estimated_steps == 0:
            self._estimated_steps = self._estimate_total_steps(dataset, num_epochs, steps_per_epoch)
        return super().train(
            dataset=dataset,
            num_epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            batch_fn=batch_fn,
            use_amp=use_amp,
            eval_every_epochs=eval_every_epochs,
            eval_dataset=eval_dataset,
            resume_from=resume_from,
            prefetch_batches=prefetch_batches,
        )

    def state_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            'model': self._model.state_dict(),
            'optimizers': {name: opt.state_dict() for name, opt in self._optimizers.items()},
            'schedulers': {name: sch.state_dict() for name, sch in self._schedulers.items() if sch is not None},
        }
        if self._ema is not None:
            payload['ema'] = self._ema.state_dict()
        payload.update(self._extra_state_payload())
        return payload

    def load_state_payload(self, payload: Dict[str, Any]) -> None:
        if not self._setup_done:
            self._pending_payload = payload
            return
        self._apply_payload(payload)

    def _apply_payload(self, payload: Dict[str, Any]) -> None:
        if 'model' in payload:
            self._model.load_state_dict(payload['model'])
        if 'ema' in payload and self._ema is not None:
            self._ema.load_state_dict(payload['ema'])
        for name, state in payload.get('optimizers', {}).items():
            if name in self._optimizers:
                self._optimizers[name].load_state_dict(state)
        for name, state in payload.get('schedulers', {}).items():
            if name in self._schedulers and self._schedulers[name] is not None:
                self._schedulers[name].load_state_dict(state)
        self._load_extra_payload(payload)

    def _extra_state_payload(self) -> Dict[str, Any]:
        return {}

    def _load_extra_payload(self, payload: Dict[str, Any]) -> None:
        pass
