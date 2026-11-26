"""Block-level training: grouped GEMM in MoE on/off, and its interaction with compile_train."""
import copy
import sys

import torch

sys.path.insert(0, '.')

from codon.exp.block.hyper_lastest import BasicBlock

CFG = dict(dim=768, num_heads=8, num_kv_heads=2, num_streams=4, num_kda=3,
           kda_head_k_dim=128, kda_expand_v=1.0, moe_top_k=2, moe_num_experts=8,
           moe_num_shared_experts=1, moe_hidden_features=2048, gqa_ffn='moe',
           value_residual='learnable', dynamic=True, dropout=0.0)


def ab(pairs, warmup=2, iters=8):
    for _ in range(warmup):
        for fn in pairs.values():
            fn()
    torch.cuda.synchronize()
    acc = {k: [] for k in pairs}
    for _ in range(iters):
        for k, fn in pairs.items():
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            fn()
            t1.record()
            torch.cuda.synchronize()
            acc[k].append(t0.elapsed_time(t1))
    for v in acc.values():
        v.sort()
    return {k: v[len(v) // 2] for k, v in acc.items()}


def main():
    torch.manual_seed(0)
    ref = BasicBlock(**CFG).cuda().bfloat16().train()
    loop = copy.deepcopy(ref)
    for layer in loop.layers:
        if hasattr(layer.inner.ffn, 'moe'):
            layer.inner.ffn.moe.grouped_train = False
    grp = copy.deepcopy(ref)

    for L in (128, 256, 512):
        x = torch.randn(4, 1, L, 768, device='cuda', dtype=torch.bfloat16)
        rows = 4 * L

        def make(m):
            def step():
                for p in m.parameters():
                    p.grad = None
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = m(x).output
                out.float().pow(2).mean().backward()
            return step

        r = ab({'loop': make(loop), 'grouped': make(grp)})
        print(f'L={L} (rows={rows}): loop {r["loop"]:.2f} | grouped {r["grouped"]:.2f} '
              f'-> {r["loop"] / r["grouped"]:.2f}x')

    # 与 compile_train 的相互作用：编译后的子层里还能不能用 grouped
    comp = BasicBlock(**CFG, compile_train=True).cuda().bfloat16().train()
    comp.load_state_dict(ref.state_dict())
    x = torch.randn(4, 1, 128, 768, device='cuda', dtype=torch.bfloat16)
    for p in comp.parameters():
        p.grad = None
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = comp(x).output
    out.float().pow(2).mean().backward()
    failed = [i for i, layer in enumerate(comp.layers)
              if getattr(layer, '_compile_train_failed', False)]
    print(f'compile_train + grouped: fallback layers {failed}')
    x = torch.randn(4, 1, 128, 768, device='cuda', dtype=torch.bfloat16)

    def step():
        for p in comp.parameters():
            p.grad = None
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = comp(x).output
        o.float().pow(2).mean().backward()

    print(f'compile_train + grouped step: {ab({"compiled": step})["compiled"]:.2f} ms')
    for L in (256, 512):
        x = torch.randn(4, 1, L, 768, device='cuda', dtype=torch.bfloat16)

        def step():
            for p in comp.parameters():
                p.grad = None
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = comp(x).output
            o.float().pow(2).mean().backward()

        print(f'  compiled L={L}: {ab({"c": step})["c"]:.2f} ms')


if __name__ == '__main__':
    main()
