'''
scratch：不同 token 长度下各个子层的耗时。

被测对象是 `BasicBlock`（`codon/exp/block/hyper_lastest.py`）：

    3 x Cell(KimiDeltaAttention + MoE)  +  1 x Cell(MultiHeadAttention + MoE)

每个 `Cell` 外面包一层 `HyperConnectionBlock`。测量粒度：

    block     整个 block（HC 展开 + 4 个子层 + reduce）
    sub KDA   单个 KDA 子层（HC 混合 + attn + ffn），取 3 个子层平均
    sub GQA   最后一个 GQA 子层
    kda attn  只有 KDA 模块（投影 / short conv / L2 norm / 门控 / 核 / epilogue）
    kda op    其中 `chunk_kimi_delta_rule` 单独计时（同形状 fp32，B=1）
    gqa attn  只有 GQA 模块（投影 + SDPA + 门控）
    ffn MoE   只有 MoE FFN

计时方法：**连续跑固定时长求吞吐**（而不是每次调用一对 CUDA event）。

原因：这台机器（RTX 5070 Laptop）跑「一堆小 kernel」时时钟会掉到 255 MHz，
而每次调用都同步会被 Windows 调度插队，单次 event 计时在同一份代码上能差 3-5 倍
（实测同一 L=1 前向：19.9 ms / 70 ms / 83 ms 都出现过）。连续跑 1 秒以上，
时钟自然升满，且同步只发生在窗口首尾，结果稳定得多；每格取多轮最小值。

用法：
    python -X utf8 scratch_layer_latency.py
    python -X utf8 scratch_layer_latency.py --dtype fp32 --lengths 64 256 1024
    python -X utf8 scratch_layer_latency.py --lengths 1 512 2048 --batch 2
    python -X utf8 scratch_layer_latency.py --chunk-sweep
'''

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from codon.exp.block.hyper_lastest import BasicBlock
from codon.ops.attn_cuda import chunk_kimi_delta_rule


# --------------------------------------------------------------------------- #
# 计时工具
# --------------------------------------------------------------------------- #
def bench(fn, warmup_s=0.3, run_s=0.5, rounds=8):
    '''连续跑 `run_s` 秒求每次调用的平均墙钟耗时，重复 `rounds` 轮取最小值。

    这台机器的方差极大：同一份代码、同一份输入，连续两轮能差 3-16 倍
    （实测 block@L=2048 的六轮：151 / 2113 / 130 / 890 / 133 / 590 ms，
    ffn@L=2048：20 / 6.5 / 28 / 6.2 / 28 / 6.0 ms）。所以取「多轮最小值」，
    它最接近 GPU 稳定升频时的真实吞吐。

    Returns:
        float: 单次调用平均耗时（ms）。
    '''
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < warmup_s:
        fn()
    torch.cuda.synchronize()

    best = float('inf')
    for _ in range(rounds):
        torch.cuda.synchronize()
        start = time.perf_counter()
        n = 0
        while (time.perf_counter() - start) < run_s:
            fn()
            n += 1
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - start) * 1000.0 / max(n, 1))
    return best


def fmt(ms):
    return '        -' if ms is None else f'{ms:9.2f}'


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def build_block(dtype, qat='none'):
    block = BasicBlock(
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
        qat=qat,
    )
    return block.to(dtype).cuda().eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lengths', type=int, nargs='+',
                        default=[1, 64, 128, 256, 512, 1024, 2048])
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--dtype', type=str, default='bf16', choices=['bf16', 'fp32'])
    parser.add_argument('--qat', type=str, default='none')
    parser.add_argument('--run-s', type=float, default=0.5,
                        help='每个目标每轮连续跑的秒数')
    parser.add_argument('--rounds', type=int, default=8,
                        help='每个目标重复多少轮取最小值；调大可压噪声（本机默认 8 才稳），代价是线性变慢')
    parser.add_argument('--chunk-sweep', action='store_true',
                        help='额外扫描 KDA 核在不同 chunk_size 下的耗时')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit('需要 CUDA')

    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    device = 'cuda'
    B = args.batch

    block = build_block(dtype, qat=args.qat)
    n_streams = block.num_streams
    n_sub = block.num_sublayers
    cells = [block.layers[i].inner for i in range(n_sub)]
    kda = cells[0].attn
    H, Dk, Dv = kda.num_heads, kda.dk, kda.dv
    run_kw = dict(run_s=args.run_s, rounds=args.rounds)

    n_params = sum(p.numel() for p in block.parameters())
    print(f'device={torch.cuda.get_device_name(0)}  dtype={args.dtype}  qat={args.qat}  '
          f'B={B}  streams={n_streams}  params={n_params / 1e6:.1f}M')
    print(f'sublayers={n_sub} ({block.num_kda}x KDA + 1x GQA)  '
          f'Dk={Dk} Dv={Dv} heads={H}  chunk_size={kda.chunk_size}')

    header = (
        f'{"L":>6} | {"block":>9} | {"sub KDA":>9} {"sub GQA":>9} | '
        f'{"kda attn":>9} {"kda op":>9} | '
        f'{"gqa attn":>9} | {"ffn MoE":>9} | {"peak MB":>8}'
    )
    print()
    print(header)
    print('-' * len(header))

    for L in args.lengths:
        x_streams = torch.randn(n_streams, B, L, block.dim, device=device, dtype=dtype)
        x = torch.randn(B, L, block.dim, device=device, dtype=dtype)

        q = torch.randn(B, H, L, Dk, device=device, dtype=torch.float32)
        k = torch.nn.functional.normalize(
            torch.randn(B, H, L, Dk, device=device, dtype=torch.float32), dim=-1)
        v = torch.randn(B, H, L, Dv, device=device, dtype=torch.float32)
        beta = torch.rand(B, H, L, device=device, dtype=torch.float32)
        g = -torch.rand(B, H, L, Dk, device=device, dtype=torch.float32) * 0.1

        with torch.inference_mode():
            torch.cuda.reset_peak_memory_stats()

            block_ms = bench(lambda: block(hidden_states=x_streams), **run_kw)
            peak = torch.cuda.max_memory_allocated() / 1024**2

            attn_kda = bench(lambda: cells[0].attn(hidden_states=x), **run_kw)
            kda_op = bench(lambda: chunk_kimi_delta_rule(
                q, k, v, beta, g, chunk_size=kda.chunk_size), **run_kw)

            sub_kda = sum(
                bench(lambda i=i: block.layers[i](hidden_states=x_streams), **run_kw)
                for i in range(block.num_kda)
            ) / block.num_kda
            sub_gqa = bench(
                lambda: block.layers[n_sub - 1](hidden_states=x_streams), **run_kw)

            attn_gqa = bench(lambda: cells[-1].attn(hidden_states=x), **run_kw)
            ffn_moe = bench(lambda: cells[0].ffn(cells[0].ffn_norm(x)), **run_kw)

        print(
            f'{L:>6} | {fmt(block_ms)} | {fmt(sub_kda)} {fmt(sub_gqa)} | '
            f'{fmt(attn_kda)} {fmt(kda_op)} | '
            f'{fmt(attn_gqa)} | {fmt(ffn_moe)} | {peak:8.0f}'
        )
        del x_streams, x, q, k, v, beta, g
        torch.cuda.empty_cache()

    print()
    print('单位 ms（连续吞吐，各格取多轮最小值）。'
          'sub = 该子层的 HC 混合 + attn + ffn；'
          'kda attn 含投影/conv/norm/门控/核/epilogue，kda op 是其中 '
          '`chunk_kimi_delta_rule` 单独计时。')

    if args.chunk_sweep:
        print()
        print(f'KDA 核（chunk_kimi_delta_rule，fp32，B={B} H={H} Dk={Dk} Dv={Dv}）'
              '在不同 chunk_size 下的耗时：')
        chunks = [16, 32, 64, 128]
        print(f'{"L":>6} | ' + ' '.join(f'{"C=" + str(c):>9}' for c in chunks))
        print('-' * (9 + 11 * len(chunks)))
        for L in [512, 2048]:
            q = torch.randn(B, H, L, Dk, device=device, dtype=torch.float32)
            k = torch.nn.functional.normalize(
                torch.randn(B, H, L, Dk, device=device, dtype=torch.float32), dim=-1)
            v = torch.randn(B, H, L, Dv, device=device, dtype=torch.float32)
            beta = torch.rand(B, H, L, device=device, dtype=torch.float32)
            g = -torch.rand(B, H, L, Dk, device=device, dtype=torch.float32) * 0.1
            with torch.inference_mode():
                row = [bench(lambda c=c: chunk_kimi_delta_rule(
                    q, k, v, beta, g, chunk_size=c), **run_kw) for c in chunks]
            print(f'{L:>6} | ' + ' '.join(fmt(t) for t in row))
            del q, k, v, beta, g
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
