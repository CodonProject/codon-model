'''
decode 基准：eager 逐 token vs CUDA Graph 重放。

模型：`HyperStack`（每 block = 3×KDA + 1×GQA，HC 4 流，MoE FFN），bf16，B=1。
只计 decode 循环（prefill 在计时之外重做），每轮取最小值。
'''
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from codon.exp.block.hyper_lastest import HyperStack
from codon.exp.decode_graph import DecodeGraph


def build(num_blocks: int) -> HyperStack:
    return HyperStack(
        num_blocks=num_blocks,
        dim=768,
        num_heads=8,
        num_kv_heads=2,
        num_streams=4,
        num_kda=3,
        kda_head_k_dim=128,
        kda_expand_v=1.0,
        moe_top_k=2,
        moe_num_experts=8,
        moe_num_shared_experts=1,
        moe_use_aux_loss=True,
        moe_use_gate=True,
        moe_hidden_features=2048,
        gqa_ffn='moe',
        value_residual='learnable',
        dynamic=True,
        dropout=0.0,
    )


def measure_eager(model, prompt, tokens, iters: int) -> float:
    best = float('inf')
    for _ in range(iters):
        caches = model.alloc_cache()
        with torch.no_grad():
            model(prompt, past_key_values=caches)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for i, tok in enumerate(tokens):
                model(tok, past_key_values=caches, embedding_start=prompt.shape[1] + i)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3 / len(tokens)


def measure_graph(model, prompt, tokens, iters: int) -> tuple:
    caches = model.alloc_cache()
    with torch.no_grad():
        model(prompt, past_key_values=caches)
    for block in caches:
        for cache in block:
            enabler = getattr(cache, 'enable_static_window', None)
            if enabler is not None:
                enabler(capacity=prompt.shape[1] + len(tokens) + 2)

    graph = DecodeGraph(model, caches, warmup=1)
    with torch.no_grad():
        for i, tok in enumerate(tokens):
            graph.step(tok, start_pos=prompt.shape[1] + i)
    torch.cuda.synchronize()
    print(f'captured {len(graph)} graphs', flush=True)

    best = float('inf')
    for _ in range(iters):
        start = time.perf_counter()
        with torch.no_grad():
            for i, tok in enumerate(tokens):
                graph.step(tok, start_pos=prompt.shape[1] + i)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3 / len(tokens), len(graph)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--prefill', type=int, default=8)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--iters', type=int, default=3)
    parser.add_argument('--dtype', default='bf16')
    parser.add_argument('--mode', default='all', choices=('all', 'eager', 'graph'))
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    n_sub = args.blocks * 4

    model = build(args.blocks).cuda().to(dtype).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'blocks={args.blocks} sublayers={n_sub} params={n_params / 1e6:.1f}M '
          f'dtype={args.dtype} prefill={args.prefill} steps={args.steps}', flush=True)

    prompt = torch.randn(1, args.prefill, 768, device='cuda', dtype=dtype)
    tokens = [torch.randn(1, 1, 768, device='cuda', dtype=dtype) for _ in range(args.steps)]

    result = {'sublayers': n_sub}
    if args.mode in ('all', 'eager'):
        result['eager_ms_per_token'] = round(measure_eager(model, prompt, tokens, args.iters), 3)
        print(f"eager: {result['eager_ms_per_token']:.3f} ms/token", flush=True)
    if args.mode in ('all', 'graph'):
        replay_ms, n_graphs = measure_graph(model, prompt, tokens, args.iters)
        result['graph_replay_ms_per_token'] = round(replay_ms, 3)
        result['num_graphs'] = n_graphs
        print(f'graph replay: {replay_ms:.3f} ms/token', flush=True)
        if 'eager_ms_per_token' in result:
            result['speedup'] = round(result['eager_ms_per_token'] / replay_ms, 2)

    result['peak_MB'] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
