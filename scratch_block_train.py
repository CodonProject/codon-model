"""Train-time (grad + autocast bf16) per-module breakdown: KDA / GQA / MoE FFN / HC.

Usage: python -X utf8 scratch_block_train.py --L 512
"""
import argparse
import sys
import time

import torch

sys.path.insert(0, '.')

from codon import *  # noqa: F401,F403
from codon.exp.block.hyper_lastest import BasicBlock


def bench(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, default=512)
    ap.add_argument('--B', type=int, default=1)
    ap.add_argument('--iters', type=int, default=5)
    args = ap.parse_args()

    dev = 'cuda'
    torch.manual_seed(0)
    block = BasicBlock(
        dim=768, num_heads=8, num_kv_heads=2, num_streams=4, num_kda=3,
        kda_head_k_dim=128, kda_expand_v=1.0, moe_top_k=2, moe_num_experts=8,
        moe_num_shared_experts=1, moe_hidden_features=2048, gqa_ffn='moe',
        dropout=0.0,
    ).to(dev).bfloat16()
    cells = [l.inner for l in block.layers]
    x = torch.randn(4, args.B, args.L, 768, device=dev, dtype=torch.bfloat16)

    def time_module(name, fn):
        def run():
            block.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = fn()
                out = out.output if hasattr(out, 'output') else out
                out.float().pow(2).mean().backward()
        t = bench(run, warmup=2, iters=args.iters)
        print(f'{name:16s} {t:8.2f} ms')
        return t

    print(f'block params {sum(p.numel() for p in block.parameters()) / 1e6:.1f}M  L={args.L}')

    total = time_module('block(4x)', lambda: block(hidden_states=x))
    kda = time_module('kda attn', lambda: cells[0].attn(hidden_states=cells[0].attn_norm(x[0])))
    gqa = time_module('gqa attn', lambda: cells[3].attn(hidden_states=cells[3].attn_norm(x[0])))
    ffn = time_module('moe ffn', lambda: cells[0].ffn(cells[0].ffn_norm(cells[0].attn_norm(x[0]))))
    print(f'sum(3*kda+gqa+4*ffn) = {3 * kda + gqa + 4 * ffn:.2f} ms  vs block {total:.2f} ms')


if __name__ == '__main__':
    main()
