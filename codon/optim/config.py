'''
Configuration objects for the codon optimizers.

Each config is a :class:`codon.config.BasicConfig` (``@configclass``) that can
be constructed with keyword arguments, loaded from JSON/YAML, serialized back
and passed around like any other config object.  ``build`` is a thin factory:

    from codon.optim.config import AdamWConfig, MuonConfig

    opt = AdamWConfig(lr=1e-3, weight_decay=0.01).build(model.parameters())
    muon_opt = MuonConfig(lr=1e-3).build(matrix_parameters)
'''
from typing import Callable, Optional, Tuple

import torch

from codon.config import configclass, field

from .adamw import build_adamw
from .joint import build_muon_adamw
from .muon import Muon
from .row_sparse_adam import RowSparseAdam
from .zero import ZeroRedundancyOptimizer

__all__ = [
    'AdamWConfig',
    'MuonConfig',
    'RowSparseAdamConfig',
    'ZeroRedundancyConfig',
    'JointMuonAdamWConfig',
]


def _validate_betas(betas: Tuple[float, float], name: str) -> Tuple[float, float]:
    if len(betas) != 2:
        raise ValueError(f'{name}: betas must be a (beta1, beta2) pair, got {betas!r}')
    for beta in betas:
        if not 0.0 <= beta < 1.0:
            raise ValueError(f'{name}: betas must be in [0, 1), got {betas!r}')
    return (float(betas[0]), float(betas[1]))


@configclass
class AdamWConfig:
    '''Configuration for :func:`codon.optim.build_adamw`.

    ``build(params)`` forwards ``betas``, ``eps``, ``weight_decay`` and
    ``fused`` to :func:`build_adamw`.
    '''
    lr: float = 3e-4
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    fused: Optional[bool] = None

    def __post_init__(self) -> None:
        self.lr = float(self.lr)
        self.betas = _validate_betas(tuple(self.betas), type(self).__name__)
        self.eps = float(self.eps)
        self.weight_decay = float(self.weight_decay)
        if self.lr < 0:
            raise ValueError(f'Invalid learning rate: {self.lr}')
        if self.eps < 0:
            raise ValueError(f'Invalid epsilon value: {self.eps}')
        if self.weight_decay < 0:
            raise ValueError(f'Invalid weight_decay: {self.weight_decay}')
        self.validate()

    def to_kwargs(self) -> dict:
        return {
            'lr': self.lr,
            'betas': tuple(self.betas),
            'eps': self.eps,
            'weight_decay': self.weight_decay,
            'fused': self.fused,
        }

    def build(self, params):
        return build_adamw(params, **self.to_kwargs())


@configclass
class MuonConfig:
    '''Configuration for :class:`codon.optim.Muon`.'''
    lr: float = 1e-3
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        self.lr = float(self.lr)
        self.momentum = float(self.momentum)
        self.nesterov = bool(self.nesterov)
        self.ns_steps = int(self.ns_steps)
        self.weight_decay = float(self.weight_decay)
        if self.lr < 0:
            raise ValueError(f'Invalid learning rate: {self.lr}')
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError(f'Invalid momentum value: {self.momentum}')
        if self.ns_steps < 1:
            raise ValueError(f'Invalid ns_steps value: {self.ns_steps}')
        if self.weight_decay < 0:
            raise ValueError(f'Invalid weight_decay: {self.weight_decay}')
        self.validate()

    def to_kwargs(self) -> dict:
        return {
            'lr': self.lr,
            'momentum': self.momentum,
            'nesterov': self.nesterov,
            'ns_steps': self.ns_steps,
            'weight_decay': self.weight_decay,
        }

    def build(self, params) -> Muon:
        return Muon(params, **self.to_kwargs())


@configclass
class RowSparseAdamConfig:
    '''Configuration for :class:`codon.optim.RowSparseAdam` (Engram tables).'''
    lr: float = 1e-3
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    state_dtype: Optional[torch.dtype] = None

    def __post_init__(self) -> None:
        self.lr = float(self.lr)
        self.betas = _validate_betas(tuple(self.betas), type(self).__name__)
        self.eps = float(self.eps)
        self.weight_decay = float(self.weight_decay)
        if self.lr < 0:
            raise ValueError(f'Invalid learning rate: {self.lr}')
        if self.eps < 0:
            raise ValueError(f'Invalid epsilon value: {self.eps}')
        if self.weight_decay < 0:
            raise ValueError(f'Invalid weight_decay: {self.weight_decay}')
        self.validate()

    def to_kwargs(self) -> dict:
        return {
            'lr': self.lr,
            'betas': tuple(self.betas),
            'eps': self.eps,
            'weight_decay': self.weight_decay,
            'state_dtype': self.state_dtype,
        }

    def build(self, params) -> RowSparseAdam:
        return RowSparseAdam(params, **self.to_kwargs())


@configclass
class ZeroRedundancyConfig:
    '''Configuration for :class:`codon.optim.ZeroRedundancyOptimizer`.

    With ``enabled=False`` (default) :meth:`wrap` returns the optimizer
    unchanged, so the config can be used as an opt-in switch.
    '''
    enabled: bool = False
    group: Optional[object] = None
    shard_mode: str = 'element'
    average: bool = True
    grad_clip_norm: Optional[float] = None

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.shard_mode = str(self.shard_mode).lower()
        self.average = bool(self.average)
        if self.shard_mode not in ('element', 'param'):
            raise ValueError(
                f"shard_mode must be 'element' or 'param', got {self.shard_mode!r}")
        if self.grad_clip_norm is not None:
            self.grad_clip_norm = float(self.grad_clip_norm)
            if self.grad_clip_norm < 0:
                raise ValueError(
                    f'grad_clip_norm must be non-negative, got {self.grad_clip_norm}')
        self.validate()

    def to_kwargs(self) -> dict:
        return {
            'group': self.group,
            'shard_mode': self.shard_mode,
            'average': self.average,
            'grad_clip_norm': self.grad_clip_norm,
        }

    def wrap(self, optimizer, group=None):
        if not self.enabled:
            return optimizer
        kwargs = self.to_kwargs()
        if group is not None:
            kwargs['group'] = group
        return ZeroRedundancyOptimizer(optimizer, **kwargs)

    build = wrap


@configclass
class JointMuonAdamWConfig:
    '''Configuration for :func:`codon.optim.build_muon_adamw`.

    ``adamw`` configures the AdamW child (embedding / norm / 1-D parameters),
    ``muon`` configures the Muon child (matrix-like parameters).  The Muon
    child learning rate is ``adamw.lr * muon_lr_multiplier`` unless
    ``muon_lr`` is set explicitly.
    '''
    adamw: AdamWConfig = field(default_factory=AdamWConfig)
    muon: MuonConfig = field(default_factory=MuonConfig)
    muon_lr_multiplier: float = 1.0
    muon_lr: Optional[float] = None
    exclude_muon_fn: Optional[Callable[[str, torch.Tensor], bool]] = None

    def __post_init__(self) -> None:
        self.muon_lr_multiplier = float(self.muon_lr_multiplier)
        if self.muon_lr is not None:
            self.muon_lr = float(self.muon_lr)
            if self.muon_lr < 0:
                raise ValueError(f'Invalid muon_lr: {self.muon_lr}')
        if self.muon_lr_multiplier <= 0:
            raise ValueError(
                f'muon_lr_multiplier must be positive, got {self.muon_lr_multiplier}')
        self.validate()

    def build(self, named_params):
        return build_muon_adamw(
            named_params,
            lr=self.adamw.lr,
            betas=tuple(self.adamw.betas),
            eps=self.adamw.eps,
            weight_decay=self.adamw.weight_decay,
            fused=self.adamw.fused,
            muon_lr=self.muon_lr,
            muon_lr_multiplier=self.muon_lr_multiplier,
            muon_momentum=self.muon.momentum,
            muon_nesterov=self.muon.nesterov,
            muon_ns_steps=self.muon.ns_steps,
            muon_weight_decay=self.muon.weight_decay,
            exclude_muon_fn=self.exclude_muon_fn,
        )
