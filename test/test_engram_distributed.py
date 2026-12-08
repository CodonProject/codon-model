'''
Sharded Engram tests (two gloo CPU processes).

Each rank owns a contiguous block of the lookup tables. Table blocks may be
uneven (``num_tables`` does not have to be divisible by the world size). The
tests cover:

* forward parity with a single-process full-table model;
* local table gradients (each rank only sees its own block);
* the DDP averaging helper (all-reduce sum / world);
* two AdamW steps against a single-process model on the concatenated batch
  with a mean loss;
* per-rank checkpoint shards (same-world reload and rank-0 merge).

Run with: python -m pytest test/test_engram_distributed.py -q
'''
import os
import socket
import sys
import unittest

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from codon.block.engram import Engram, EngramConfig


WORLD_SIZE = 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _config(num_heads: int = 4, orders=(2, 3)) -> EngramConfig:
    return EngramConfig(
        vocab_size=64,
        hidden_size=16,
        ngram_orders=orders,
        num_heads=num_heads,
        head_dim=4,
        table_size=97,
        conv_kernel=4,
        conv_dilation=3,
        zero_init_output=False,
    )


def _replicate(config: EngramConfig):
    '''Full model plus a sharded model holding the matching table block.'''
    full = Engram(config)
    sharded = Engram(config, shard_group=dist.group.WORLD)
    rank = dist.get_rank()
    start = sharded._block_starts[rank]
    length = sharded.local_num_tables
    with torch.no_grad():
        sharded.tables.copy_(full.tables[start:start + length])
        full_params = dict(full.named_parameters())
        for name, parameter in sharded.named_parameters():
            if name != 'tables':
                parameter.copy_(full_params[name])
    return full, sharded


def _run_parity(rank: int, port: int) -> None:
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}',
        rank=rank, world_size=WORLD_SIZE,
    )
    try:
        torch.manual_seed(0)
        checks = {}
        full, sharded = _replicate(_config())

        torch.manual_seed(123 + rank)
        ids = torch.randint(0, 64, (2, 6))
        hidden = torch.randn(2, 6, 16)

        full_out = full(hidden, input_ids=ids).hidden_states
        sharded_out = sharded(hidden, input_ids=ids).hidden_states
        checks['forward'] = torch.allclose(sharded_out, full_out, atol=1e-5)

        grad = torch.randn_like(full_out)
        full_out.backward(grad)
        sharded_out.backward(grad)
        checks['w_v_grad'] = torch.allclose(
            sharded.w_v.weight.grad, full.w_v.weight.grad, atol=1e-6
        )
        checks['conv_grad'] = torch.allclose(
            sharded.conv.weight.grad, full.conv.weight.grad, atol=1e-6
        )
        start = sharded._block_starts[rank]
        length = sharded.local_num_tables
        # The sharded block gradient already sums every rank's batch, so the
        # reference is the sum of the *full* table gradients sliced at our block.
        full_grad = full.tables.grad.detach().contiguous()
        gathered_grads = [torch.empty_like(full_grad) for _ in range(WORLD_SIZE)]
        dist.all_gather(gathered_grads, full_grad)
        expected_tables = sum(
            other[start:start + length] for other in gathered_grads
        )
        checks['tables_grad'] = torch.allclose(
            sharded.tables.grad, expected_tables, atol=1e-6
        )
        checks['gather_tables'] = torch.allclose(
            sharded.gather_tables(), full.tables, atol=1e-6
        )

        # Data-parallel table gradient: the reverse all-to-all already summed
        # every rank's contribution, so prepare only applies the 1/world leg.
        expected = (expected_tables / WORLD_SIZE).clone()
        sharded.prepare_sharded_grads_for_ddp()
        checks['ddp_average'] = torch.allclose(
            sharded.tables.grad, expected, atol=1e-6
        )

        names = list(checks)
        local = torch.tensor([float(checks[n]) for n in names], dtype=torch.float64)
        out = [torch.zeros_like(local) for _ in range(WORLD_SIZE)]
        dist.all_gather(out, local)
        if rank == 0:
            for source_rank, values in enumerate(out):
                for index, name in enumerate(names):
                    if values[index].item() < 0.5:
                        raise AssertionError(
                            f'rank {source_rank} failed check: {name}'
                        )
    finally:
        dist.destroy_process_group()


def _run_uneven(rank: int, port: int) -> None:
    '''num_tables = 3 orders * 3 heads = 9 with world 2 -> blocks of 4/5.'''
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}',
        rank=rank, world_size=WORLD_SIZE,
    )
    try:
        torch.manual_seed(7)
        config = _config(num_heads=3, orders=(2, 3, 4))
        full, sharded = _replicate(config)
        checks = {
            'layout': [4, 5] == sharded._block_lens,
            'num_tables': sharded.num_tables == 9,
        }
        torch.manual_seed(31 + rank)
        ids = torch.randint(0, 64, (2, 5))
        hidden = torch.randn(2, 5, 16)
        reference = full(hidden, input_ids=ids).hidden_states
        result = sharded(hidden, input_ids=ids).hidden_states
        checks['forward'] = torch.allclose(result, reference, atol=1e-5)
        if not all(checks.values()):
            raise AssertionError(f'rank {rank} failed: {checks}')
    finally:
        dist.destroy_process_group()


def _run_training(rank: int, port: int) -> None:
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}',
        rank=rank, world_size=WORLD_SIZE,
    )
    try:
        torch.manual_seed(0)
        config = _config()
        full, sharded = _replicate(config)
        full_train = Engram(config)
        full_train.load_state_dict(full.state_dict())
        opt_sharded = torch.optim.AdamW(sharded.parameters(), lr=0.01)
        opt_full = torch.optim.AdamW(full_train.parameters(), lr=0.01)

        torch.manual_seed(123 + rank)
        ids = torch.randint(0, 64, (2, 6))
        hidden = torch.randn(2, 6, 16)
        torch.manual_seed(900 + rank)
        target = torch.randn(2, 6, 16)
        # The single-process reference sees the concatenation of both ranks.

        def _all_ranks_batches():
            gathered_ids = [torch.empty_like(ids) for _ in range(WORLD_SIZE)]
            gathered_hidden = [torch.empty_like(hidden) for _ in range(WORLD_SIZE)]
            gathered_target = [torch.empty_like(target) for _ in range(WORLD_SIZE)]
            dist.all_gather(gathered_ids, ids.contiguous())
            dist.all_gather(gathered_hidden, hidden.contiguous())
            dist.all_gather(gathered_target, target.contiguous())
            return (
                torch.cat(gathered_ids, dim=0),
                torch.cat(gathered_hidden, dim=0),
                torch.cat(gathered_target, dim=0),
            )

        combined_ids, combined_hidden, combined_target = _all_ranks_batches()
        for _ in range(2):
            opt_sharded.zero_grad(set_to_none=True)
            out = sharded(hidden, input_ids=ids).hidden_states
            ((out - target) ** 2).mean().backward()
            # DDP would average dense grads; tables are sharded, so each rank
            # first reduces its local table grad and then averages.
            for parameter in sharded.parameters():
                if parameter is sharded.tables:
                    continue
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                parameter.grad.mul_(1.0 / WORLD_SIZE)
            sharded.prepare_sharded_grads_for_ddp()
            opt_sharded.step()

            opt_full.zero_grad(set_to_none=True)
            ref = full_train(combined_hidden, input_ids=combined_ids).hidden_states
            ((ref - combined_target) ** 2).mean().backward()
            opt_full.step()

        gathered_tables = [torch.empty_like(sharded.tables) for _ in range(WORLD_SIZE)]
        dist.all_gather(gathered_tables, sharded.tables.contiguous())
        checks = {
            'tables': torch.allclose(
                torch.cat(gathered_tables, dim=0), full_train.tables, atol=1e-4
            ),
        }
        trained = dict(full_train.named_parameters())
        for name, parameter in sharded.named_parameters():
            if name == 'tables':
                continue
            checks[f'param_{name}'] = torch.allclose(
                parameter, trained[name], atol=1e-4
            )

        names = list(checks)
        local = torch.tensor([float(checks[n]) for n in names], dtype=torch.float64)
        out = [torch.zeros_like(local) for _ in range(WORLD_SIZE)]
        dist.all_gather(out, local)
        if rank == 0:
            for source_rank, values in enumerate(out):
                for index, name in enumerate(names):
                    if values[index].item() < 0.5:
                        raise AssertionError(
                            f'rank {source_rank} failed check: {name}'
                        )
    finally:
        dist.destroy_process_group()


def _run_checkpoint(rank: int, port: int) -> None:
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}',
        rank=rank, world_size=WORLD_SIZE,
    )
    try:
        torch.manual_seed(5)
        config = _config()
        full, sharded = _replicate(config)

        # Same world size: every rank reloads its own shard.
        shard = sharded.checkpoint_shard()
        restored = Engram(config, shard_group=dist.group.WORLD)
        restored.load_checkpoint_shard(shard)

        # Collect all shards on rank 0; merge into a rank-1 full table.
        gathered = [None for _ in range(WORLD_SIZE)]
        dist.all_gather_object(gathered, shard)
        checks = {
            'same_world_tables': torch.allclose(
                restored.tables.detach().cpu(), sharded.tables.detach().cpu()
            ),
        }
        if rank == 0:
            single = Engram(config)
            single.load_state_dict(full.state_dict())
            single.load_checkpoint_shards(gathered)
            checks['merged_tables'] = torch.allclose(
                single.tables, full.tables, atol=1e-6
            )
        else:
            checks['merged_tables'] = True

        names = list(checks)
        local = torch.tensor([float(checks[n]) for n in names], dtype=torch.float64)
        out = [torch.zeros_like(local) for _ in range(WORLD_SIZE)]
        dist.all_gather(out, local)
        if rank == 0:
            for source_rank, values in enumerate(out):
                for index, name in enumerate(names):
                    if values[index].item() < 0.5:
                        raise AssertionError(
                            f'rank {source_rank} failed check: {name}'
                        )
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available(), 'torch.distributed is not available')
class TestShardedEngram(unittest.TestCase):
    def test_parity_and_ddp_average(self):
        mp.spawn(_run_parity, args=(_free_port(),), nprocs=WORLD_SIZE, join=True)

    def test_uneven_num_tables(self):
        mp.spawn(_run_uneven, args=(_free_port(),), nprocs=WORLD_SIZE, join=True)

    def test_sharded_training_matches_full(self):
        mp.spawn(_run_training, args=(_free_port(),), nprocs=WORLD_SIZE, join=True)

    def test_checkpoint_shards(self):
        mp.spawn(_run_checkpoint, args=(_free_port(),), nprocs=WORLD_SIZE, join=True)


if __name__ == '__main__':
    unittest.main()
