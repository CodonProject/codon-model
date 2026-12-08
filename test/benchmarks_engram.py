'''Micro-benchmarks for the Engram block.

Measures the pieces that matter for serving/training throughput without needing
a full language model:

  * vectorized N-gram hashing (`build_ngram_indices`),
  * table gather on device vs. host-offloaded gather (dedup hit rate),
  * Engram forward (+ backward with sparse table gradients),
  * streaming `forward_step` vs. one full `forward` over the same prefix,
  * chunked vs. full memory path peak allocation.

CPU timings are fine for relative comparisons; pass `--device cuda` for real
numbers and CUDA peak memory. Run:

    python test/benchmarks_engram.py --device cuda --batch 8 --seq 512
'''
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codon.block.engram import Engram, EngramConfig
from codon.ops.engram import build_ngram_indices


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(fn, trials=10, device=torch.device('cpu'), warmup=2):
    for _ in range(warmup):
        fn()
    synchronize(device)
    start = time.perf_counter()
    for _ in range(trials):
        fn()
    synchronize(device)
    return (time.perf_counter() - start) / trials


def peak_memory(device):
    if device.type != 'cuda':
        return None
    return torch.cuda.max_memory_allocated(device) / 1024 ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--seq', type=int, default=512)
    parser.add_argument('--d-model', type=int, default=256)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--head-dim', type=int, default=80)
    parser.add_argument('--table-size', type=int, default=262_144)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    print(f'device={device} batch={args.batch} seq={args.seq} '
          f'd={args.d_model} heads={args.heads} head_dim={args.head_dim} '
          f'table={args.table_size}')

    ids = torch.randint(0, 32_000, (args.batch, args.seq), device=device)
    hidden = torch.randn(args.batch, args.seq, args.d_model, device=device)

    # 1. Hash index construction.
    def hash_once():
        build_ngram_indices(ids, num_heads=args.heads)

    hash_s = timed(hash_once, args.trials, device)
    print(f'hash(int64): {hash_s * 1e3:.3f} ms/call, '
          f'{hash_s / (args.batch * args.seq) * 1e9:.2f} ns/token')

    def hash_once_i32():
        build_ngram_indices(ids, num_heads=args.heads, index_dtype=torch.int32)

    hash32_s = timed(hash_once_i32, args.trials, device)
    print(f'hash(int32): {hash32_s * 1e3:.3f} ms/call '
          f'({hash32_s / hash_s:.2f}x int64)')

    # 2. Device gather vs host-offloaded gather.
    cfg = dict(vocab_size=32_000, hidden_size=args.d_model, ngram_orders=(2, 3),
               num_heads=args.heads, head_dim=args.head_dim,
               table_size=args.table_size, conv_kernel=4, conv_dilation=3,
               zero_init_output=False)
    engram = Engram(EngramConfig(**cfg)).to(device)
    indices = engram.prefetch_indices(ids)
    flat = indices.reshape(-1, engram.num_tables)
    unique_rows = len(torch.unique(flat, dim=0))
    hit_rate = unique_rows / flat.shape[0]
    gather_s = timed(lambda: engram.lookup(indices), args.trials, device)
    print(f'gather(device): {gather_s * 1e3:.3f} ms/call, '
          f'unique-row ratio {hit_rate:.3%} ({unique_rows}/{flat.shape[0]})')

    offload = Engram(EngramConfig(**cfg), offload_tables=True).to(device)
    offload.load_state_dict(engram.state_dict())
    offload_s = timed(lambda: offload.lookup(indices), args.trials, device)
    print(f'gather(offload, dedup): {offload_s * 1e3:.3f} ms/call')

    no_dedup = Engram(
        EngramConfig(**cfg, offload_dedup=False), offload_tables=True
    ).to(device)
    no_dedup.load_state_dict(engram.state_dict())
    no_dedup_s = timed(lambda: no_dedup.lookup(indices), args.trials, device)
    print(f'gather(offload, no dedup): {no_dedup_s * 1e3:.3f} ms/call')

    # 2b. Checkpoint payload: rank-0 full-table gather vs. local shard.
    def checkpoint_once():
        return engram.checkpoint_meta()

    def shard_once():
        return engram.checkpoint_shard()

    meta_s = timed(checkpoint_once, args.trials, torch.device('cpu'))
    shard_s = timed(shard_once, args.trials, torch.device('cpu'))
    print(f'checkpoint: full meta {meta_s * 1e3:.3f} ms, '
          f'shard {shard_s * 1e3:.3f} ms')

    # 3. Forward / backward.
    def forward_once():
        return engram(hidden, indices=indices).hidden_states.sum()

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    forward_s = timed(forward_once, args.trials, device)
    fwd_peak = peak_memory(device)

    def backward_once():
        engram.zero_grad(set_to_none=True)
        forward_once().backward()

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    backward_s = timed(backward_once, max(3, args.trials // 2), device)
    bwd_peak = peak_memory(device)
    print(f'forward: {forward_s * 1e3:.3f} ms'
          + (f', peak {fwd_peak:.1f} MiB' if fwd_peak else ''))
    print(f'forward+backward: {backward_s * 1e3:.3f} ms'
          + (f', peak {bwd_peak:.1f} MiB' if bwd_peak else ''))

    # 4. Streaming vs full-prefix recompute.
    with torch.no_grad():
        sb = min(args.batch, 4)
        state = engram.init_state(sb, device=device)
        step_hidden = hidden[:sb, -1]

        def stream_once():
            eng_state = engram.init_state(sb, device=device)
            out = None
            for t in range(min(16, args.seq)):
                out = engram.forward_step(step_hidden, ids[:sb, t], eng_state)
                eng_state = out.state
            return out.hidden_states

        stream_s = timed(stream_once, args.trials, device)
    print(f'streaming: {stream_s * 1e3:.3f} ms for 16 steps '
          f'({stream_s / 16 * 1e3:.3f} ms/step, batch={sb})')

    # 5. Chunked memory path.
    chunked = Engram(EngramConfig(**cfg, memory_chunk_size=max(1, args.seq // 8)))
    chunked.load_state_dict(engram.state_dict())
    chunked.to(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    chunk_s = timed(lambda: chunked(hidden, indices=indices).hidden_states.sum(),
                    args.trials, device)
    chunk_peak = peak_memory(device)
    print(f'chunked forward: {chunk_s * 1e3:.3f} ms'
          + (f', peak {chunk_peak:.1f} MiB' if chunk_peak else ''))


if __name__ == '__main__':
    main()
