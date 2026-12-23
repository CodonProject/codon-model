r"""Small torch.distributed helpers shared by expert parallelism and ZeRO-1.

This module deliberately wraps only the primitives the training code needs:
process-group bootstrapping from environment variables, an autograd-aware
all-to-all for token dispatch/combine, and a tiny helper to exchange per-rank
counts before an all-to-all.
"""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist


def is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank(group=None) -> int:
    """Rank inside ``group`` (0 when distributed is not initialized)."""
    if not is_initialized():
        return 0
    if group is None:
        return dist.get_rank()
    return dist.get_rank(group)


def get_world_size(group=None) -> int:
    """World size of ``group`` (1 when distributed is not initialized)."""
    if not is_initialized():
        return 1
    if group is None:
        return dist.get_world_size()
    return dist.get_world_size(group)


def rank_world() -> Tuple[int, int]:
    """``(rank, world_size)`` from the live process group, ``(0, 1)`` if uninitialized."""
    if not is_initialized():
        return 0, 1
    return dist.get_rank(), dist.get_world_size()


def shard_by_rank(
    items: Sequence[Any],
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    *,
    pad: bool = False,
) -> List[Any]:
    """Split ``items`` across data-parallel ranks.

    Rank ``r`` owns ``items[r::world_size]`` (strided, disjoint and covering the
    whole sequence).  With ``pad=True`` every rank is padded (by cycling its own
    slice) to ``ceil(len(items) / world_size)`` items, so all ranks execute the
    same number of batches per epoch -- required when collectives (ZeRO / EP)
    run inside the step.  Padded entries duplicate samples of that rank only.
    """
    rank = get_rank() if rank is None else int(rank)
    world_size = get_world_size() if world_size is None else int(world_size)
    world_size = max(1, world_size)
    # Only copy when the input is not already a list; shard_by_rank never
    # mutates its input, so the extra full copy is pure waste for large
    # in-memory epoch lists.
    data = items if isinstance(items, list) else list(items)
    if world_size == 1:
        return data
    local = data[rank::world_size]
    if pad and local:
        target = (len(data) + world_size - 1) // world_size
        if len(local) < target:
            local = local + [local[i % len(local)] for i in range(target - len(local))]
    return local


def init_from_env(
    backend: Optional[str] = None,
    timeout: Optional[timedelta] = None,
    set_device: bool = True,
) -> tuple[int, int]:
    """Initialize a process group from ``RANK``/``WORLD_SIZE``/``MASTER_*``.

    Intended for ``torchrun`` (or plain ``env://`` launches).  A single-process
    launch with no distributed environment variables is a no-op and returns
    ``(0, 1)``.  When CUDA is available the current device is switched to the
    local rank, which is the convention torchrun expects.
    """
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available in this build")
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()

    env = os.environ
    if "RANK" not in env and "WORLD_SIZE" not in env:
        return 0, 1

    world_size = int(env.get("WORLD_SIZE", "1"))
    local_rank = int(env.get("LOCAL_RANK", "0"))
    if world_size <= 1:
        return 0, 1

    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    if set_device and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if timeout is None:
        timeout = timedelta(seconds=1800)

    # env:// reads MASTER_ADDR, MASTER_PORT, RANK and WORLD_SIZE.
    if "MASTER_ADDR" not in env:
        env.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in env:
        env.setdefault("MASTER_PORT", "29500")

    dist.init_process_group(backend=backend, init_method="env://", timeout=timeout)
    return dist.get_rank(), dist.get_world_size()


def destroy() -> None:
    if is_initialized():
        dist.destroy_process_group()


class _AllToAll(torch.autograd.Function):
    """Differentiable ``dist.all_to_all_single`` along dim 0."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, input_splits, output_splits, group):
        ctx.input_splits = tuple(int(x) for x in input_splits)
        ctx.output_splits = tuple(int(x) for x in output_splits)
        ctx.group = group
        out = tensor.new_empty((sum(ctx.output_splits),) + tuple(tensor.shape[1:]))
        if sum(ctx.input_splits) or sum(ctx.output_splits):
            dist.all_to_all_single(
                out,
                tensor.contiguous(),
                output_split_sizes=list(ctx.output_splits),
                input_split_sizes=list(ctx.input_splits),
                group=group,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_input = grad_output.new_empty(
            (sum(ctx.input_splits),) + tuple(grad_output.shape[1:])
        )
        if sum(ctx.input_splits) or sum(ctx.output_splits):
            dist.all_to_all_single(
                grad_input,
                grad_output.contiguous(),
                output_split_sizes=list(ctx.input_splits),
                input_split_sizes=list(ctx.output_splits),
                group=ctx.group,
            )
        return grad_input, None, None, None


def all_to_all_single(
    tensor: torch.Tensor,
    input_splits: Sequence[int],
    output_splits: Sequence[int],
    group=None,
) -> torch.Tensor:
    """All-to-all along dim 0 with autograd support.

    ``input_splits[i]`` rows are sent to rank ``i``; ``output_splits[i]`` rows
    are received from rank ``i``.  Both must contain one entry per rank in
    ``group`` and match on every rank.
    """
    if input_splits is None or output_splits is None:
        raise ValueError("input_splits and output_splits are required")
    input_splits = tuple(int(x) for x in input_splits)
    output_splits = tuple(int(x) for x in output_splits)
    return _AllToAll.apply(tensor, input_splits, output_splits, group)


def all_to_all_counts(
    send_counts: torch.Tensor, group=None
) -> torch.Tensor:
    """Exchange per-rank token counts before an all-to-all.

    ``send_counts[r]`` is how many rows this rank sends to rank ``r``.  The
    returned tensor contains how many rows this rank receives from each rank.
    """
    if not is_initialized():
        return send_counts.clone()
    if send_counts.dim() != 1:
        raise ValueError("send_counts must be 1-D")
    recv = torch.empty_like(send_counts)
    dist.all_to_all_single(recv, send_counts.contiguous(), group=group)
    return recv


__all__ = [
    "all_to_all_counts",
    "all_to_all_single",
    "destroy",
    "get_rank",
    "get_world_size",
    "init_from_env",
    "is_initialized",
    "rank_world",
    "shard_by_rank",
]
