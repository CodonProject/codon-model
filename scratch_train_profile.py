'''训练步剖析：分阶段耗时 + top kernel + 显存。

用法：
    python -X utf8 scratch_train_profile.py --model hyper --L 512
    python -X utf8 scratch_train_profile.py --model dense --L 1024 --profile
'''
import argparse
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '.')

from codon import *  # noqa: F401,F403
from codon.block.attention import MultiHeadAttention
from codon.block.mlp import MLP
from codon.exp.block.hyper_lastest import HyperStack


class DenseStack(nn.Module):
    '''MotifA1 风格：embedding + N × (MHA + SwiGLU)，pre-norm 残差。'''

    def __init__(self, vocab=8192, dim=768, layers=8, heads=8, kv_heads=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.norms = nn.ModuleList([nn.RMSNorm(dim) for _ in range(2 * layers)])
        self.attns = nn.ModuleList([
            MultiHeadAttention(hidden_size=dim, num_heads=heads, num_kv_heads=kv_heads,
                               use_qk_norm=True, use_gate=True, is_causal=True, bias=False)
            for _ in range(layers)
        ])
        self.ffns = nn.ModuleList([
            MLP.SwiGLU(in_features=dim, hidden_features=dim * 8 // 3, dropout=0.0)
            for _ in range(layers)
        ])
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        for i, (attn, ffn) in enumerate(zip(self.attns, self.ffns)):
            x = x + attn(hidden_states=self.norms[2 * i](x)).output
            x = x + ffn(self.norms[2 * i + 1](x))
        return self.head(x)


class HyperLMPipe(nn.Module):
    def __init__(self, vocab, dim, stack):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.stack = stack
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        out = self.stack(x)
        return self.head(out.output)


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
    ap.add_argument('--model', default='hyper', choices=['hyper', 'dense'])
    ap.add_argument('--L', type=int, default=512)
    ap.add_argument('--B', type=int, default=1)
    ap.add_argument('--blocks', type=int, default=2)
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--compile-step', action='store_true')
    ap.add_argument('--compile-mode', default='default',
                    choices=['default', 'reduce-overhead', 'max-autotune'])
    ap.add_argument('--kda-compile-train', action='store_true',
                    help='KDA 子层整层 torch.compile（训练态，含反向）')
    ap.add_argument('--kda-compile-op', action='store_true',
                    help='只编译 KDA 块内核（训练态，含反向）')
    ap.add_argument('--compile-train-layers', action='store_true',
                    help='每个子层（attn+ffn+HC）单独 torch.compile（训练态）')
    args = ap.parse_args()

    dev = 'cuda'
    torch.manual_seed(0)
    vocab = 8192

    if args.model == 'hyper':
        stack = HyperStack(
            num_blocks=args.blocks, dim=768, num_heads=8, num_kv_heads=2, num_streams=4,
            num_kda=3, kda_head_k_dim=128, kda_expand_v=1.0,
            moe_top_k=2, moe_num_experts=8, moe_num_shared_experts=1,
            moe_hidden_features=2048, gqa_ffn='moe', dropout=0.0,
            kda_compile_train=args.kda_compile_train,
            kda_compile_op=args.kda_compile_op,
            compile_train=args.compile_train_layers,
        )
        model = HyperLMPipe(vocab, 768, stack)
    else:
        model = DenseStack(vocab, 768, args.layers)

    ids = torch.randint(0, vocab, (args.B, args.L), device=dev)
    model = model.to(dev).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'model={args.model} params={n_params / 1e6:.1f}M shape={tuple(ids.shape)}')

    if args.compile:
        model = torch.compile(model, dynamic=False, mode=args.compile_mode)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)

    def raw_loss():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(ids)
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ids.reshape(-1))

    fwd = raw_loss
    if args.compile_step:
        fwd = torch.compile(raw_loss, dynamic=False, mode=args.compile_mode)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = fwd()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    t_fwd = bench(fwd, iters=args.iters)
    t_bwb = bench(lambda: (opt.zero_grad(set_to_none=True), fwd().backward()), iters=args.iters)
    t_clip = bench(lambda: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0), iters=args.iters)
    t_opt = bench(lambda: opt.step(), iters=args.iters)
    t_step = bench(step, iters=args.iters)

    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2 ** 20

    tok = ids.numel()
    bwd_only = max(t_bwb - t_fwd, 0.0)
    print(f'fwd        {t_fwd:8.2f} ms')
    print(f'bwd        {bwd_only:8.2f} ms   (fwd+bwd {t_bwb:.2f})')
    print(f'clip       {t_clip:8.2f} ms')
    print(f'opt.step   {t_opt:8.2f} ms')
    print(f'full step  {t_step:8.2f} ms   ({tok / (t_step / 1e3) / 1e3:.1f}k tok/s)')
    print(f'peak       {peak:8.1f} MB')

    if args.profile:
        from torch.profiler import ProfilerActivity, profile
        for _ in range(2):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            step()
            torch.cuda.synchronize()
        evts = prof.key_averages()
        total = sum(e.self_device_time_total for e in evts)
        n_kernels = sum(e.count for e in evts)
        print(f'\nkernels total {total / 1e3:.2f} ms, launches {n_kernels}, events {len(evts)}')
        rows = sorted(evts, key=lambda e: -e.self_device_time_total)[:12]
        for e in rows:
            print(f'  {e.self_device_time_total / 1e3:7.2f} ms  {e.count:4d}  {e.key[:66]}')


if __name__ == '__main__':
    main()
