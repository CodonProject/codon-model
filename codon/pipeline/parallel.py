'''Shared data/optimizer-parallel helpers for the SFT and RL pipelines.

Pretrain carries the same logic inline; this module keeps the SFT/RL paths in
sync with it without importing the (much heavier) pretrain module.

Semantics
---------
* ``ep_expert_param_ids`` finds the routed-expert parameters that exist only as
  a rank-local slice under expert parallelism (``ParallelMoE``). They must stay
  outside replicated-parameter ZeRO sharding.
* ``scale_ep_expert_grads`` divides those gradients by the data-parallel world
  size, matching DDP's dense-gradient averaging for the replicated dense
  parameters. It is applied only when the pipeline builds a
  ``ZeroRedundancyOptimizer``; plain external DDP already averages dense grads
  itself and the caller is responsible for an equivalent EP reduction.
'''
from __future__ import annotations

import os
from typing import Iterable, Optional, Set, Tuple

import torch


def is_distributed_ready() -> bool:
    try:
        import torch.distributed as dist
    except ImportError:
        return False
    return bool(dist.is_available() and dist.is_initialized())


def ep_expert_param_ids(model: torch.nn.Module) -> Set[int]:
    '''Parameter ids of routed experts that are sharded across an EP group.'''
    ids: Set[int] = set()
    for module in model.modules():
        if getattr(module, 'ep_size', 1) > 1 and hasattr(module, 'parallel_experts'):
            ids.update(id(p) for p in module.parallel_experts.parameters())
    return ids


def scale_ep_expert_grads(model: torch.nn.Module, ep_param_ids: Iterable[int],
                          world_size: Optional[int] = None) -> int:
    '''Divide routed-expert gradients by ``world_size`` (DDP averaging parity).

    Returns the world size used (1 = no-op).
    '''
    ids = set(ep_param_ids or ())
    if not ids:
        return 1
    if not is_distributed_ready():
        return 1
    import torch.distributed as dist
    world = dist.get_world_size() if world_size is None else int(world_size)
    if world <= 1:
        return 1
    inv = 1.0 / world
    for p in model.parameters():
        if id(p) in ids and p.grad is not None:
            p.grad.mul_(inv)
    return world


def scale_sharded_table_grads(model: torch.nn.Module,
                              world_size: Optional[int] = None) -> int:
    '''Match sharded Engram table gradients to averaged dense DDP gradients.'''
    if not is_distributed_ready():
        return 1
    import torch.distributed as dist
    world = dist.get_world_size() if world_size is None else int(world_size)
    if world <= 1:
        return 1
    for module in model.modules():
        if getattr(module, 'is_sharded', False) and hasattr(
                module, 'prepare_sharded_grads_for_ddp'):
            module.prepare_sharded_grads_for_ddp()
    return world


def wrap_zero(optimizer: torch.optim.Optimizer, *, grad_clip_norm: Optional[float] = None,
              shard_mode: str = 'element'):
    '''Wrap ``optimizer`` in ``ZeroRedundancyOptimizer`` (ZeRO-1).'''
    from codon.optim.zero import ZeroRedundancyOptimizer
    clip = grad_clip_norm if grad_clip_norm and grad_clip_norm > 0 else None
    return ZeroRedundancyOptimizer(
        optimizer, shard_mode=shard_mode, average=True, grad_clip_norm=clip)


def require_distributed(feature: str = 'distributed_optimizer') -> None:
    if not is_distributed_ready():
        raise RuntimeError(
            f'{feature}=True requires torch.distributed to be initialized '
            '(e.g. torchrun or codon.distributed.init_from_env())')


def distributed_rank_world() -> Tuple[int, int]:
    '''Live ``(rank, world_size)``, falling back to ``RANK``/``WORLD_SIZE`` env.'''
    if is_distributed_ready():
        import torch.distributed as dist
        return dist.get_rank(), dist.get_world_size()
    try:
        rank = int(os.environ.get('RANK', '0'))
        world = int(os.environ.get('WORLD_SIZE', '1'))
    except (TypeError, ValueError):
        return 0, 1
    return rank, max(world, 1)


def has_rank_suffix(path: str) -> bool:
    base = os.path.basename(path)
    if base.endswith('.pt') and '.rank' in base:
        suffix = base.rsplit('.rank', 1)[1][:-3]
        return suffix.isdigit()
    return False


def rank_checkpoint_path(path: str, rank: int, sharded: bool) -> str:
    '''Append ``.rank{rank}.pt`` once when the checkpoint must be per-rank.'''
    if not sharded or has_rank_suffix(path):
        return path
    return f'{path}.rank{rank}.pt'


def resolve_checkpoint_path(path: str, rank: int, *, sharded: bool,
                            require_rank_file: bool) -> str:
    '''Map a user-supplied checkpoint path to this rank's per-rank file.'''
    if not sharded or has_rank_suffix(path):
        return path
    candidate = f'{path}.rank{rank}.pt'
    if os.path.exists(candidate):
        return candidate
    if require_rank_file:
        raise FileNotFoundError(
            f'per-rank checkpoint for rank {rank} not found at {candidate}')
    return path
