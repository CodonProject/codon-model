'''Joint optimizer: drive several optimizers (e.g. Muon + AdamW) as one.

Training stacks often split parameters between different update rules: Muon for
2-D/4-D matrix-like weights, AdamW for embeddings, norms and other 1-D / decay
parameters.  Building separate optimizers works but forces pipelines to loop
over them, build one LR scheduler per optimizer, and store separate state-dict
entries.

`JointOptimizer` is a thin composite that presents one ``torch.optim.Optimizer``
interface over several child optimizers:

- ``param_groups`` is the flattened list of the children's parameter groups
  (the group dicts are shared, so an LR scheduler attached to the joint
  optimizer updates every child's learning rate, keeping per-group ratios such
  as a Muon LR multiplier intact).
- ``step()`` / ``zero_grad()`` dispatch to every child.
- ``state_dict()`` / ``load_state_dict()`` store / restore each child under its
  name, so checkpoints remain self-describing.
- ``sync_from_params()`` is forwarded to children that expose it (ZeRO-1
  wrappers need it after model weights are loaded).

`build_muon_adamw()` is the convenience constructor that classifies named
parameters into a Muon child and an AdamW child using the same rules as
PretrainPipeline: 2-D / 4-D non-embedding weights go to Muon, embeddings,
``proj_out.weight``, 1-D and norm parameters go to AdamW.

Note on ZeRO-1: Muon requires whole-parameter sharding (``shard_mode='param'``)
while AdamW uses element sharding, so each child must be wrapped in
``ZeroRedundancyOptimizer`` *before* being combined.
'''
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Callable, Dict, Optional, Tuple

import torch

from .base import BasicOptimizer
from .adamw import build_adamw
from .muon import Muon

__all__ = ['JointOptimizer', 'build_muon_adamw']

_STATE_MARKER = '__joint_optimizer__'
_STATE_VERSION = 1
_NOT_FOUND = object()


class _ChildStateView(Mapping):
    '''Read-only live mapping over the disjoint states of child optimizers.

    Child optimizers keep state in ``defaultdict(dict)``; a plain ``ChainMap``
    looks keys up with ``state[key]``, which invokes the first child's
    ``__missing__`` for keys owned by a later child and pollutes its state with
    empty entries.  This view uses non-mutating lookups instead.
    '''

    __slots__ = ('_maps',)

    def __init__(self, children):
        maps = []
        for opt in children:
            state = getattr(opt, 'state', None)
            maps.append({} if state is None else state)
        self._maps = tuple(maps)

    def __getitem__(self, key):
        for state in self._maps:
            if isinstance(state, dict):
                value = dict.get(state, key, _NOT_FOUND)
            else:
                value = state[key] if key in state else _NOT_FOUND
            if value is not _NOT_FOUND:
                return value
        raise KeyError(key)

    def __iter__(self):
        for state in self._maps:
            yield from state

    def __len__(self):
        return sum(len(state) for state in self._maps)


def _validate_children(
    optimizers: Mapping[str, torch.optim.Optimizer],
) -> Dict[str, torch.optim.Optimizer]:
    children: Dict[str, torch.optim.Optimizer] = {}
    seen: Dict[int, str] = {}
    for name, opt in optimizers.items():
        if not isinstance(name, str) or not name:
            raise TypeError(
                f'JointOptimizer child names must be non-empty strings, got {name!r}')
        if not isinstance(opt, torch.optim.Optimizer):
            raise TypeError(
                f'JointOptimizer child {name!r} must be a torch.optim.Optimizer, '
                f'got {type(opt).__name__}')
        for group in opt.param_groups:
            for p in group['params']:
                owner = seen.get(id(p))
                if owner is not None:
                    raise ValueError(
                        f'parameter is registered in two joint optimizer children: '
                        f'{owner!r} and {name!r}')
                seen[id(p)] = name
        children[name] = opt
    return children


def _clone_state(value):
    '''Recursively clone tensors in an optimizer state dict.'''
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: _clone_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_state(v) for v in value)
    return value


def _optimizer_params(opt: torch.optim.Optimizer):
    '''Full parameter list of a child optimizer (handles ZeRO wrappers).'''
    managed = getattr(opt, 'managed_params', None)
    if managed is not None:
        return list(managed() if callable(managed) else managed)
    return [
        param
        for group in opt.param_groups
        for param in group['params']
    ]


class JointOptimizer(BasicOptimizer):
    '''Composite optimizer delegating to named child optimizers.

    Args:
        optimizers: non-empty mapping ``name -> torch.optim.Optimizer``.  A
            parameter may belong to at most one child.
    '''

    def __init__(self, optimizers: Mapping[str, torch.optim.Optimizer]):
        if not isinstance(optimizers, Mapping) or len(optimizers) == 0:
            raise ValueError(
                'JointOptimizer expects a non-empty mapping name -> optimizer')
        children = _validate_children(optimizers)

        self._optimizers = children
        defaults: Dict = {}
        for opt in children.values():
            defaults.update(getattr(opt, 'defaults', {}) or {})
        # Optimizer.__init__ rejects an empty parameter list; seed it with one
        # child's real parameter, then attach the flattened child groups below.
        seed_params = None
        for opt in children.values():
            for group in opt.param_groups:
                if group['params']:
                    seed_params = list(group['params'])
                    break
            if seed_params is not None:
                break
        self._allow_add_group = True
        try:
            super().__init__([{'params': seed_params}], defaults)
        finally:
            self._allow_add_group = False
        self.defaults = defaults
        self._refresh_param_groups()

    def _refresh_param_groups(self) -> None:
        '''Rebuild the flattened group view after a child's groups were replaced.'''
        self.param_groups = [
            group
            for opt in self._optimizers.values()
            for group in opt.param_groups
        ]

    def replace_children(self, optimizers: Mapping[str, torch.optim.Optimizer]):
        '''Swap child optimizers (e.g. wrap each in a ZeRO sharding optimizer).

        Names must stay identical so parameter ownership and checkpoints remain
        aligned.  Parameters referenced by the new children must match the
        current ones.
        '''
        children = _validate_children(optimizers)
        if set(children) != set(self._optimizers):
            raise ValueError(
                f'JointOptimizer.replace_children must keep the same child names: '
                f'expected {sorted(self._optimizers)}, got {sorted(children)}')
        old_params = {
            id(p): name
            for name, opt in self._optimizers.items()
            for p in _optimizer_params(opt)
        }
        new_params = {
            id(p): name
            for name, opt in children.items()
            for p in _optimizer_params(opt)
        }
        if old_params != new_params:
            raise ValueError(
                'JointOptimizer.replace_children must keep the same parameters')
        # Keep the original child order so the flattened param_groups (and thus
        # the order in which child optimizers step) stays deterministic even if
        # the caller passed the mapping in a different order.
        self._optimizers = {name: children[name] for name in self._optimizers}
        self._refresh_param_groups()

    # ------------------------------------------------------------------ state view
    @property
    def state(self):
        '''Live read-through view over the child states (no per-access copy).'''
        return _ChildStateView(self._optimizers.values())

    @state.setter
    def state(self, value):
        # Optimizer.__init__ assigns an empty defaultdict; the real state lives
        # in the children and is exposed through the getter above.
        self._placeholder_state = value

    @property
    def child_optimizers(self) -> Dict[str, torch.optim.Optimizer]:
        return dict(self._optimizers)

    def add_param_group(self, param_group):
        if getattr(self, '_allow_add_group', False):
            return super().add_param_group(param_group)
        raise RuntimeError(
            'JointOptimizer does not support add_param_group after construction; '
            'add parameters to the child optimizers instead')

    # ------------------------------------------------------------------ update
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self._optimizers.values():
            opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True):
        for opt in self._optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def sync_from_params(self) -> None:
        '''Forward the weight-refresh hook to children that support it (ZeRO).'''
        for opt in self._optimizers.values():
            sync = getattr(opt, 'sync_from_params', None)
            if callable(sync):
                sync()

    # ------------------------------------------------------------------ checkpoint
    def state_dict(self):
        return {
            _STATE_MARKER: _STATE_VERSION,
            'optimizers': {
                name: opt.state_dict() for name, opt in self._optimizers.items()
            },
            'kinds': {
                name: type(opt).__name__ for name, opt in self._optimizers.items()
            },
        }

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict) or _STATE_MARKER not in state_dict:
            raise ValueError(
                'JointOptimizer.load_state_dict expected a JointOptimizer checkpoint '
                '(missing __joint_optimizer__ marker); load legacy separate-optimizer '
                'checkpoints through the pipeline migration path instead')
        children = state_dict.get('optimizers')
        if not isinstance(children, dict):
            raise ValueError('JointOptimizer checkpoint has no optimizers mapping')
        missing = sorted(set(self._optimizers) - set(children))
        extra = sorted(set(children) - set(self._optimizers))
        if missing or extra:
            raise ValueError(
                f'JointOptimizer child optimizer mismatch: missing={missing}, '
                f'unexpected={extra}')
        kinds = state_dict.get('kinds') or {}
        for name, child_state in children.items():
            expected = kinds.get(name)
            actual = type(self._optimizers[name]).__name__
            if expected is not None and expected != actual:
                raise ValueError(
                    f'JointOptimizer child {name!r} type mismatch: checkpoint has '
                    f'{expected}, current optimizer is {actual}')
            # torch's Optimizer.load_state_dict keeps tensor references from
            # the source dict; clone so the joint optimizer never aliases the
            # state dict it was loaded from.
            self._optimizers[name].load_state_dict(_clone_state(child_state))
        # Child load_state_dict replaces each child's param_groups list; keep
        # the joint's flattened view pointing at the current group dicts.
        self._refresh_param_groups()

    def load_legacy_state_dict(self, adamw_state, muon_state) -> None:
        '''Restore a checkpoint saved as two separate optimizers (legacy layout).'''
        self._optimizers['adamw'].load_state_dict(_clone_state(adamw_state))
        self._optimizers['muon'].load_state_dict(_clone_state(muon_state))
        self._refresh_param_groups()


def _default_excludes_muon(name: str, param: torch.Tensor) -> bool:
    low = name.lower()
    return 'emb' in low or low.endswith('proj_out.weight')


def build_muon_adamw(
    named_params: Iterable[Tuple[str, torch.Tensor]],
    *,
    lr: float = 3e-4,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    fused: Optional[bool] = None,
    muon_lr: Optional[float] = None,
    muon_lr_multiplier: float = 1.0,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    muon_weight_decay: float = 0.0,
    exclude_muon_fn: Optional[Callable[[str, torch.Tensor], bool]] = None,
) -> JointOptimizer:
    '''Build one ``JointOptimizer`` holding a Muon child and an AdamW child.

    Classification follows ``PretrainPipeline``: a trainable parameter goes to
    Muon when it is 2-D or 4-D and is not excluded (by default names containing
    ``emb`` or ending in ``proj_out.weight`` stay on AdamW).  Remaining 1-D /
    norm parameters use AdamW with zero weight decay; other parameters use
    AdamW with ``weight_decay``.
    '''
    if lr < 0:
        raise ValueError(f'Invalid learning rate: {lr}')
    if weight_decay < 0:
        raise ValueError(f'Invalid weight_decay: {weight_decay}')

    muon_params = []
    decay = []
    no_decay = []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        low = name.lower()
        excluded = (
            bool(exclude_muon_fn(name, param))
            if exclude_muon_fn is not None
            else _default_excludes_muon(name, param)
        )
        if param.ndim in (2, 4) and not excluded:
            muon_params.append(param)
            continue
        if param.ndim <= 1 or 'norm' in low:
            no_decay.append(param)
        else:
            decay.append(param)

    adamw_groups = []
    if decay:
        adamw_groups.append({'params': decay, 'weight_decay': weight_decay})
    if no_decay:
        adamw_groups.append({'params': no_decay, 'weight_decay': 0.0})

    children: Dict[str, torch.optim.Optimizer] = {}
    if adamw_groups:
        children['adamw'] = build_adamw(
            adamw_groups, lr=lr, betas=betas, eps=eps,
            weight_decay=weight_decay, fused=fused,
        )
    if muon_params:
        children['muon'] = Muon(
            muon_params,
            lr=lr * muon_lr_multiplier if muon_lr is None else muon_lr,
            momentum=muon_momentum,
            nesterov=muon_nesterov,
            ns_steps=muon_ns_steps,
            weight_decay=muon_weight_decay,
        )
    if not children:
        raise RuntimeError(
            'No trainable parameters found for build_muon_adamw')
    return JointOptimizer(children)
