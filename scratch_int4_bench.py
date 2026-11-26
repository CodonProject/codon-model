'''
INT4（W4A8）QAT 的实测：MoE FFN / 一个 Hyper 子块 / 整模型训练步。

用法：
    python -X utf8 scratch_int4_bench.py            # MoE 模块
    python -X utf8 scratch_int4_bench.py --block    # 1 个 BasicBlock
    python -X utf8 scratch_int4_bench.py --model    # HyperStack 2 块 340.9M

口径：同进程交替 A/B（`ab_bench` 在每个 round 里轮流调用各配置），取多轮最小值——
本机时钟抖动大，单发测量不可信（这个仓库前面几轮已反复踩到）。
'''

import argparse
import copy
import time

import torch

from codon.exp.block.hyper_lastest import BasicBlock, HyperStack
from codon.qat import QATPolicy, apply_qat_by_name, qat_summary


def bench(fn, warmup=3, iters=6, rounds=6):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float('inf')
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / iters * 1e3)
    return best


def ab_bench(fns, warmup=3, iters=4, rounds=6):
    '''交替计时：同一个 round 里按顺序各跑一次，避免频率漂移系统性地偏向某个配置。'''
    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    best = [float('inf')] * len(fns)
    for _ in range(rounds):
        for i, fn in enumerate(fns):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            best[i] = min(best[i], (time.perf_counter() - t0) / iters * 1e3)
    return best


def quantized(module, bits, mode='ffn', force=True):
    '''深拷贝 bf16 模块后按 `bits` 替换 FFN 投影（force=True 时连窄层也量化）。'''
    out = copy.deepcopy(module)
    apply_qat_by_name(out, QATPolicy(include=(mode,), exclude=('router', 'gate'),
                                     force_int8=force, bits=bits))
    return out


def rebuild(factory, state_dict, bits, mode='ffn', force=True):
    '''重新构造同结构模块并灌入 base 的权重（`BasicBlock` 含非叶子张量，不能 deepcopy）。'''
    m = factory()
    m.load_state_dict(state_dict)
    m = m.cuda().bfloat16()
    apply_qat_by_name(m, QATPolicy(include=(mode,), exclude=('router', 'gate'),
                                   force_int8=force, bits=bits))
    return m


def step_fn(module, x, label):
    def run():
        out = module(x)
        loss = out.float().pow(2).mean()
        loss.backward()
        for p in module.parameters():
            p.grad = None
    return run


def bench_moe(args):
    from codon.block.moe import MoE

    torch.manual_seed(0)
    base = MoE(model_dim=768, top_k=2, num_experts=8, num_shared_experts=1,
               use_gate=True, hidden_features=2048).cuda().bfloat16()
    print(f'MoE params {sum(p.numel() for p in base.parameters()) / 1e6:.1f}M')
    for T in args.tokens:
        x = torch.randn(T, 768, device='cuda', dtype=torch.bfloat16)
        variants = [('bf16', base), ('int8', quantized(base, 8)), ('int4', quantized(base, 4))]
        fns = []
        for name, m in variants:
            def run(m=m):
                out = m(x)
                loss = out.output.float().pow(2).mean()
                if out.aux_loss is not None:
                    loss = loss + 0.01 * out.aux_loss
                loss.backward()
                for p in m.parameters():
                    p.grad = None
            fns.append(run)
        ts = ab_bench(fns)
        line = f'T={T:5d} |'
        for (name, _), t in zip(variants, ts):
            line += f' {name} {t:7.3f} ms'
        line += f' | int8 {ts[0] / ts[1]:.2f}x int4 {ts[0] / ts[2]:.2f}x'
        print(line)


def _block(**kwargs):
    return BasicBlock(dim=768, num_heads=8, num_kv_heads=2, num_streams=4, num_kda=3,
                      kda_head_k_dim=128, kda_expand_v=1.0, moe_top_k=2, moe_num_experts=8,
                      moe_num_shared_experts=1, moe_hidden_features=2048,
                      gqa_ffn='moe', value_residual='learnable', dynamic=True,
                      dropout=0.0, **kwargs)


def bench_block(args):
    torch.manual_seed(0)
    base = _block().cuda().bfloat16()
    sd = base.state_dict()
    print(f'BasicBlock params {sum(p.numel() for p in base.parameters()) / 1e6:.1f}M')
    for L in args.lengths:
        x = torch.randn(4, 1, L, 768, device='cuda', dtype=torch.bfloat16)
        variants = [('bf16', base),
                    ('int8', rebuild(_block, sd, 8)),
                    ('int4', rebuild(_block, sd, 4))]
        fns = []
        for name, m in variants:
            def run(m=m):
                out = m(hidden_states=x)
                loss = out.output.float().pow(2).mean()
                if out.aux_loss is not None:
                    loss = loss + 0.01 * out.aux_loss
                loss.backward()
                for p in m.parameters():
                    p.grad = None
            fns.append(run)
        ts = ab_bench(fns, iters=3, rounds=4)
        print(f'L={L:4d} | bf16 {ts[0]:7.2f} ms | int8 {ts[1]:7.2f} ({ts[0]/ts[1]:.2f}x) '
              f'| int4 {ts[2]:7.2f} ({ts[0]/ts[2]:.2f}x)')


def _stack(**kwargs):
    return HyperStack(num_blocks=2, dim=768, num_heads=8, num_kv_heads=2, num_streams=4,
                      num_kda=3, kda_head_k_dim=128, kda_expand_v=1.0, moe_top_k=2,
                      moe_num_experts=8, moe_num_shared_experts=1, moe_hidden_features=2048,
                      gqa_ffn='moe', value_residual='learnable', dynamic=True,
                      dropout=0.0, **kwargs)


def bench_model(args):
    torch.manual_seed(0)
    import torch.nn as nn

    bf16 = _stack().cuda().bfloat16()
    print(f'HyperStack params {sum(p.numel() for p in bf16.parameters()) / 1e6:.1f}M '
          f'({bf16.num_streams} streams)')
    variants = [('bf16', bf16), ('int8', quantized(bf16, 8)), ('int4', quantized(bf16, 4))]
    for name, m in variants:
        print(f'  {name}: {qat_summary(m)["quant_layers"]} quantized layers')

    # 冻结后才有的「打包权重」字节数（W4A8 的显存收益体现在这里）
    for name, m in variants[1:]:
        for layer in m.modules():
            if name == 'int8' and layer.__class__.__name__ == 'Int8Linear':
                layer.freeze()
            if name == 'int4' and layer.__class__.__name__ == 'Int4Linear':
                layer.freeze()
    w_bf16 = sum(p.numel() * 2 for _, p in bf16.named_parameters())
    for name, m in variants[1:]:
        packed = sum(t.numel() for n, t in m.named_buffers()
                     if n.endswith('weight_u4') or n.endswith('weight_i8'))
        scales = sum(t.numel() for n, t in m.named_buffers()
                     if n.endswith('weight_scale'))
        print(f'  frozen {name}: packed {packed / 2**20:.1f} MB + scales '
              f'{scales * 4 / 2**20:.2f} MB  (bf16 master weights 仍是 {w_bf16 / 2**20:.1f} MB)')
    # 冻结只用于推理，训练测量前解冻回 QAT。
    for name, m in variants[1:]:
        for layer in m.modules():
            if hasattr(layer, 'unfreeze') and layer.__class__.__name__ in ('Int8Linear', 'Int4Linear'):
                layer.unfreeze()

    from codon.optim import build_adamw
    for L in args.lengths:
        x = torch.randn(1, L, 768, device='cuda', dtype=torch.bfloat16)
        results = {}
        for name, m in variants:
            x_ids = None
            opt = build_adamw(m.parameters(), fused=True)
            def run(m=m, opt=opt):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = m(hidden_states=x)
                    loss = out.output.float().pow(2).mean()
                    if out.aux_loss is not None:
                        loss = loss + 0.01 * out.aux_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            t = bench(run, iters=3, rounds=4)
            results[name] = (t, torch.cuda.max_memory_allocated() / 2**20)
            del opt
        line = f'L={L:4d} |'
        for name, _ in variants:
            t, mem = results[name]
            line += f' {name} {t:8.2f} ms/{mem:6.0f}MB'
        line += f' | int8 {results["bf16"][0]/results["int8"][0]:.2f}x int4 {results["bf16"][0]/results["int4"][0]:.2f}x'
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', action='store_true')
    ap.add_argument('--model', action='store_true')
    ap.add_argument('--tokens', type=int, nargs='*', default=[256, 512, 1024, 2048])
    ap.add_argument('--lengths', type=int, nargs='*', default=[128, 512])
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.model:
        bench_model(args)
    elif args.block:
        bench_block(args)
    else:
        bench_moe(args)


if __name__ == '__main__':
    main()
