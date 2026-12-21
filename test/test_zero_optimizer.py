'''
ZeRO-1 distributed optimizer tests (two gloo CPU processes).

Compares ``ZeroRedundancyOptimizer`` (element and param sharding, with and
without gradient clipping) against a single-process AdamW reference trained on
the concatenated batches.  Also checks optimizer-state sharding, state_dict
round-trips / world-size guards and the single-process delegation path.

Run with: python -m pytest test/test_zero_optimizer.py -q
'''
import os
import socket
import sys
import unittest

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

from codon.optim import ZeroRedundancyOptimizer
from codon.pipeline.pretrain import WarmupCosineSchedule


WORLD_SIZE = 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(7, 5)
        self.fc1 = nn.Linear(5, 8)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(self.emb(x))))


def _betas():
    return (0.9, 0.99)


def _param_groups(model: nn.Module):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim > 1:
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {'params': decay, 'weight_decay': 0.1},
        {'params': no_decay, 'weight_decay': 0.0},
    ]


def _make_opt(model: nn.Module, lr: float = 0.05):
    return torch.optim.AdamW(
        _param_groups(model), lr=lr, betas=_betas(), eps=1e-8, fused=False,
    )


def _make_batch(step: int, rank: int):
    g = torch.Generator().manual_seed(1000 + step * 10 + rank)
    x = torch.randint(0, 7, (4,), generator=g)
    y = torch.randn(4, 3, generator=torch.Generator().manual_seed(2000 + step * 10 + rank))
    return x, y


def _state_numel(opt) -> int:
    total = 0
    for st in opt.state.values():
        for k, v in st.items():
            if k != 'step' and torch.is_tensor(v):
                total += v.numel()
    return total


def _run_pair(rank: int, world: int, shard_mode: str, clip=None) -> None:
    torch.manual_seed(123)
    model = ToyModel()
    ref_model = ToyModel()
    ref_model.load_state_dict(model.state_dict())

    ref_opt = _make_opt(ref_model)
    wrapper = ZeroRedundancyOptimizer(
        _make_opt(model),
        shard_mode=shard_mode,
        average=True,
        grad_clip_norm=clip,
    )
    assert wrapper.param_groups is wrapper._inner.param_groups

    for step in range(2):
        batches = [_make_batch(step, i) for i in range(world)]
        x, y = batches[rank]

        wrapper.zero_grad(set_to_none=True)
        loss_local = F.mse_loss(model(x), y, reduction='mean')
        loss_local.backward()
        wrapper.step()

        ref_opt.zero_grad(set_to_none=True)
        losses = [F.mse_loss(ref_model(bx), by, reduction='mean') for bx, by in batches]
        (sum(losses) / world).backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(ref_model.parameters(), clip)
        ref_opt.step()

        for name, p in model.named_parameters():
            torch.testing.assert_close(
                p.detach(), dict(ref_model.named_parameters())[name].detach(),
                atol=1e-5, rtol=1e-4, msg=f'{shard_mode} step {step}: {name}',
            )

    # Optimizer state is actually sharded across ranks.
    local_state = _state_numel(wrapper._inner)
    total_state = torch.tensor([float(local_state)])
    dist.all_reduce(total_state, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
    total_numel = sum(p.numel() for p in model.parameters())
    if shard_mode == 'element':
        expected = sum(2 * m['padded_numel'] for m in wrapper._groups)
    else:
        expected = 2 * total_numel
    assert int(total_state.item()) == expected, (shard_mode, total_state.item(), expected)

    # state_dict round trip and world-size guard.
    state = wrapper.state_dict()
    wrapper.load_state_dict(state)
    bad = wrapper.state_dict()
    bad['__zero_redundancy__']['world_size'] = world + 1
    try:
        wrapper.load_state_dict(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('world_size mismatch should raise ValueError')

    # Scheduler construction works on the wrapper (Optimizer subclass).
    sched = WarmupCosineSchedule(wrapper, warmup_steps=2, total_steps=10)
    sched.step()
    assert all('lr' in g for g in wrapper.param_groups)

    if shard_mode == 'element':
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        wrapper.sync_from_params()
        for m in wrapper._groups:
            shard = m['shard']
            flat = torch.cat([p.detach().reshape(-1) for p in m['params']])
            start = rank * m['chunk']
            piece = flat[start:start + m['chunk']]
            if piece.numel() < m['chunk']:
                piece = torch.cat([
                    piece,
                    torch.zeros(m['chunk'] - piece.numel(), dtype=piece.dtype),
                ])
            torch.testing.assert_close(shard.detach(), piece, atol=0, rtol=0)


def _worker(rank: int, port: int) -> None:
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=WORLD_SIZE
    )
    try:
        _run_pair(rank, WORLD_SIZE, 'element')
        _run_pair(rank, WORLD_SIZE, 'param')
        _run_pair(rank, WORLD_SIZE, 'element', clip=0.05)
        _run_pair(rank, WORLD_SIZE, 'param', clip=0.05)
    finally:
        dist.destroy_process_group()


class TestZeroRedundancyOptimizer(unittest.TestCase):
    def test_zero_matches_reference(self):
        port = _free_port()
        mp.spawn(_worker, args=(port,), nprocs=WORLD_SIZE, join=True)

    def test_single_process_delegates(self):
        assert not dist.is_initialized()
        torch.manual_seed(321)
        model = ToyModel()
        ref = ToyModel()
        ref.load_state_dict(model.state_dict())
        inner = _make_opt(model)
        wrapper = ZeroRedundancyOptimizer(inner, shard_mode='element')
        assert wrapper._inner is inner
        ref_opt = _make_opt(ref)
        x = torch.randint(0, 7, (4,))
        y = torch.randn(4, 3)
        loss = F.mse_loss(model(x), y)
        wrapper.zero_grad(set_to_none=True)
        loss.backward()
        wrapper.step()
        ref_opt.zero_grad(set_to_none=True)
        F.mse_loss(ref(x), y).backward()
        ref_opt.step()
        for name, p in model.named_parameters():
            torch.testing.assert_close(p.detach(), dict(ref.named_parameters())[name].detach())

    def test_rejects_used_template(self):
        model = ToyModel()
        opt = _make_opt(model)
        x = torch.randint(0, 7, (2,))
        F.mse_loss(model(x), torch.randn(2, 3)).backward()
        opt.step()
        try:
            ZeroRedundancyOptimizer(opt)
        except ValueError:
            pass
        else:
            raise AssertionError('non-empty template state should be rejected')


if __name__ == '__main__':
    unittest.main()
