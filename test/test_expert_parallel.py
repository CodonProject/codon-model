'''
Expert-parallel tests for ``ParallelMoE`` (two gloo CPU processes).

Each rank owns a contiguous block of the routed experts (possibly uneven) and
exchanges routing pairs with all-to-all.  The tests compare against the full
(non-EP) ``ParallelMoE`` implementation:

* forward outputs per rank;
* gate / shared-expert gradients (local tokens);
* local expert gradients vs. a full model run on the concatenated batches;
* input gradients per rank;
* capacity_factor truncation parity;
* recompute and uneven expert counts.

Run with: python -m pytest test/test_expert_parallel.py -q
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

from codon.block.moe import MoE, ParallelMoE


WORLD_SIZE = 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _make_source_moe(num_experts: int, use_gate: bool) -> MoE:
    torch.manual_seed(11)
    moe = MoE(
        model_dim=8,
        top_k=2,
        num_experts=num_experts,
        num_shared_experts=1,
        use_aux_loss=False,
        use_gate=use_gate,
        hidden_features=12,
    )
    for expert in moe.experts:
        expert.dropout_p = 0.0
        expert.dropout.p = 0.0
    return moe


def _check_case(rank: int, num_experts: int, use_gate: bool, capacity_factor=None,
                recompute: bool = False) -> None:
    world = WORLD_SIZE
    moe = _make_source_moe(num_experts, use_gate)
    ref = ParallelMoE.from_moe(moe, capacity_factor=capacity_factor, recompute=recompute)
    ep = ParallelMoE.from_moe(
        moe, capacity_factor=capacity_factor, recompute=recompute,
        ep_group=dist.group.WORLD,
    )
    base, rem = divmod(num_experts, world)
    expected_local = base + (1 if rank < rem else 0)
    assert ep.num_local_experts == expected_local, (ep.num_local_experts, expected_local)
    assert ep.ep_start == rank * base + min(rank, rem)
    assert ep.parallel_experts.weight1.shape[0] == expected_local

    ref.train()
    ep.train()

    B, L, D = 2, 5, 8
    xs = [
        torch.randn(B, L, D, generator=torch.Generator().manual_seed(100 + i))
        for i in range(world)
    ]
    ts = [
        torch.randn(B, L, D, generator=torch.Generator().manual_seed(200 + i))
        for i in range(world)
    ]
    x_all = torch.cat(xs, dim=0).clone().requires_grad_(True)
    x_ep = xs[rank].clone().requires_grad_(True)
    out_all = ref(x_all)
    out_ep = ep(x_ep)
    torch.testing.assert_close(
        out_ep.output,
        out_all.output[rank * B:(rank + 1) * B],
        atol=1e-5, rtol=1e-4,
    )

    # Reference loss restricted to this rank's own rows: its gate / shared
    # gradients and input gradients are local-token gradients, matching EP.
    ref.zero_grad(set_to_none=True)
    ep.zero_grad(set_to_none=True)
    loss_slice = (
        out_all.output[rank * B:(rank + 1) * B].float() * ts[rank]
    ).sum()
    loss_slice.backward(retain_graph=True)
    loss_ep = (out_ep.output.float() * ts[rank]).sum()
    loss_ep.backward()

    torch.testing.assert_close(
        x_ep.grad, x_all.grad[rank * B:(rank + 1) * B], atol=1e-5, rtol=1e-4
    )
    ep_params = dict(ep.named_parameters())
    for name, p_ref in ref.named_parameters():
        if name.startswith('parallel_experts.'):
            continue
        assert p_ref.grad is not None, name
        torch.testing.assert_close(
            ep_params[name].grad, p_ref.grad, atol=1e-5, rtol=1e-4,
            msg=f'local gradient mismatch for {name}',
        )

    # Expert-gradient parity: reference loss summed over all ranks' rows.  The
    # local EP experts must accumulate the same gradient from tokens sent by
    # all ranks.
    ref.zero_grad(set_to_none=True)
    loss_all = sum(
        (out_all.output[i * B:(i + 1) * B].float() * ts[i]).sum()
        for i in range(world)
    )
    loss_all.backward()
    ref_expert = dict(ref.named_parameters())
    start = ep.ep_start
    for local_i in range(ep.num_local_experts):
        for attr in ('weight1', 'weight2', 'bias1', 'bias2'):
            ep_tensor = getattr(ep.parallel_experts, attr)
            ref_tensor = getattr(ref.parallel_experts, attr)
            if ep_tensor is None:
                continue
            assert ep_tensor.grad is not None, (attr, local_i)
            torch.testing.assert_close(
                ep_tensor.grad[local_i],
                ref_tensor.grad[start + local_i],
                atol=1e-5, rtol=1e-4,
                msg=f'expert gradient mismatch {attr}[{local_i}]',
            )


def _check_aux_loss(rank: int) -> None:
    world = WORLD_SIZE
    moe = _make_source_moe(4, True)
    ref = ParallelMoE.from_moe(moe, capacity_factor=None)
    ep = ParallelMoE.from_moe(moe, ep_group=dist.group.WORLD)
    ref.use_aux_loss = True
    ep.use_aux_loss = True
    ref.train()
    ep.train()
    x = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(300 + rank))
    out_ref = ref(x)
    out_ep = ep(x)
    assert out_ref.aux_loss is not None and out_ep.aux_loss is not None
    torch.testing.assert_close(out_ep.aux_loss, out_ref.aux_loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(out_ep.output, out_ref.output, atol=1e-5, rtol=1e-4)


def _check_wrappers(rank: int) -> None:
    from codon.block.ffn import MoEFFN
    from codon.block.transformer import TransformerMoEDecoder

    moe = _make_source_moe(4, True)
    ep = ParallelMoE.from_moe(moe, ep_group=dist.group.WORLD)

    ffn = MoEFFN(
        dim=8, top_k=2, num_experts=4, num_shared_experts=1,
        use_aux_loss=False, use_gate=True, hidden_features=12, dropout=0.0,
        parallel_threshold=None, ep_group=dist.group.WORLD,
    )
    assert isinstance(ffn.moe, ParallelMoE)
    assert ffn.moe.ep_size == WORLD_SIZE
    assert ffn.moe.num_local_experts == ep.num_local_experts
    ffn.moe.load_state_dict(ep.state_dict())
    ffn.eval()
    ep.eval()
    x = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(700 + rank))
    torch.testing.assert_close(ffn(x), ep(x).output, atol=1e-5, rtol=1e-4)

    decoder = TransformerMoEDecoder(
        model_dim=16, num_heads=2, num_kv_heads=2, num_experts=4,
        num_shared_experts=1, top_k=2, use_expert_gate=True, dropout=0.0,
        ep_group=dist.group.WORLD,
    )
    assert isinstance(decoder.moe, ParallelMoE)
    assert decoder.moe.ep_size == WORLD_SIZE
    assert decoder.moe.num_local_experts == 4 // WORLD_SIZE
    assert decoder.moe.ep_start == rank * (4 // WORLD_SIZE)

    from codon.motif.motif_a2 import MotifA2

    model = MotifA2(
        vocab_size=64, model_dim=16, num_layers=1, num_heads=2,
        num_kv_heads=1, dropout=0.0, ep_group=dist.group.WORLD,
    )
    layer_moe = model.decoder[0].moe
    assert isinstance(layer_moe, ParallelMoE)
    assert layer_moe.ep_size == WORLD_SIZE
    assert layer_moe.num_local_experts == 1
    model.eval()
    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(900 + rank))
    with torch.no_grad():
        logits = model(ids).logits
    assert logits.shape == (1, 4, 64)


def _check_ep_with_zero(rank: int) -> None:
    from codon.optim import ZeroRedundancyOptimizer

    world = WORLD_SIZE
    moe = _make_source_moe(4, True)
    ref = ParallelMoE.from_moe(moe)
    ep = ParallelMoE.from_moe(moe, ep_group=dist.group.WORLD)
    kw = dict(lr=0.05, betas=(0.9, 0.99), eps=1e-8, fused=False)

    ref_opt = torch.optim.AdamW(ref.parameters(), **kw)
    dense_params = [
        p for name, p in ep.named_parameters()
        if not name.startswith('parallel_experts.') and p.requires_grad
    ]
    expert_params = [
        p for name, p in ep.named_parameters()
        if name.startswith('parallel_experts.') and p.requires_grad
    ]
    wrapper = ZeroRedundancyOptimizer(
        torch.optim.AdamW(dense_params, **kw),
        shard_mode='element', average=True,
    )
    expert_opt = torch.optim.AdamW(expert_params, **kw)

    ref.train()
    ep.train()
    for step in range(2):
        xs = [
            torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(500 + step * 10 + i))
            for i in range(world)
        ]
        ts = [
            torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(600 + step * 10 + i))
            for i in range(world)
        ]

        wrapper.zero_grad(set_to_none=True)
        expert_opt.zero_grad(set_to_none=True)
        loss_ep = (ep(xs[rank]).output.float() * ts[rank]).sum()
        loss_ep.backward()
        for p in expert_params:
            assert p.grad is not None
            p.grad.mul_(1.0 / world)
        wrapper.step()
        expert_opt.step()

        ref_opt.zero_grad(set_to_none=True)
        loss_ref = sum(
            (ref(xs[i]).output.float() * ts[i]).sum() for i in range(world)
        ) / world
        loss_ref.backward()
        ref_opt.step()

        ep_params = dict(ep.named_parameters())
        ref_params = dict(ref.named_parameters())
        for name, p_ref in ref.named_parameters():
            if name.startswith('parallel_experts.'):
                continue
            torch.testing.assert_close(
                ep_params[name].detach(), p_ref.detach(),
                atol=1e-5, rtol=1e-4,
                msg=f'EP+ZeRO dense mismatch step {step}: {name}',
            )
        start = ep.ep_start
        for local_i in range(ep.num_local_experts):
            for attr in ('weight1', 'weight2', 'bias1', 'bias2'):
                ep_tensor = getattr(ep.parallel_experts, attr)
                ref_tensor = getattr(ref.parallel_experts, attr)
                if ep_tensor is None:
                    continue
                torch.testing.assert_close(
                    ep_tensor.detach()[local_i],
                    ref_tensor.detach()[start + local_i],
                    atol=1e-5, rtol=1e-4,
                    msg=f'EP+ZeRO expert mismatch step {step}: {attr}[{local_i}]',
                )


def _worker(rank: int, port: int) -> None:
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=WORLD_SIZE
    )
    try:
        _check_case(rank, 4, use_gate=True, capacity_factor=None)
        _check_case(rank, 4, use_gate=True, capacity_factor=1.0)
        _check_case(rank, 4, use_gate=False, capacity_factor=None, recompute=True)
        _check_case(rank, 3, use_gate=True, capacity_factor=None)
        _check_aux_loss(rank)
        _check_wrappers(rank)
        _check_ep_with_zero(rank)
        # chunk_size cannot be aligned across ranks yet; it must be rejected.
        moe = _make_source_moe(4, False)
        try:
            ParallelMoE.from_moe(moe, chunk_size=2, ep_group=dist.group.WORLD)
        except ValueError:
            pass
        else:
            raise AssertionError('chunk_size with ep_group should raise ValueError')
    finally:
        dist.destroy_process_group()


class TestExpertParallel(unittest.TestCase):
    def test_expert_parallel_matches_full_model(self):
        port = _free_port()
        mp.spawn(_worker, args=(port,), nprocs=WORLD_SIZE, join=True)


if __name__ == '__main__':
    unittest.main()
