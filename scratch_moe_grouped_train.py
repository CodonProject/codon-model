"""MoE training (fwd+bwd): grouped GEMM autograd vs per-expert loop."""
import copy
import sys

import torch

sys.path.insert(0, '.')

from codon.block.moe import MoE


def make(**kwargs):
    return MoE(model_dim=768, top_k=2, num_experts=8, num_shared_experts=1,
               use_aux_loss=True, use_gate=True, hidden_features=2048, **kwargs
               ).cuda().bfloat16()


def ab(pairs, warmup=2, iters=10):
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
    loop = make(grouped_train=False).train()
    grouped = make(grouped_train=True).train()
    grouped.load_state_dict(loop.state_dict())
    print(f'params {sum(p.numel() for p in loop.parameters()) / 1e6:.1f}M')

    # 正确性：fp32 全专家路由，逐参数梯度对比
    fp32_ref = MoE(model_dim=64, top_k=4, num_experts=4, num_shared_experts=1,
                   use_aux_loss=True, use_gate=True, hidden_features=64, grouped_train=False)
    fp32_grp = copy.deepcopy(fp32_ref)
    fp32_ref.grouped_train = False
    fp32_grp.grouped_train = True
    for m in (fp32_ref, fp32_grp):
        m.train()
    x = torch.randn(37, 64)
    up = torch.randn(37, 64)
    outs = []
    for m in (fp32_ref, fp32_grp):
        for p in m.parameters():
            p.grad = None
        out = m(x)
        (out.output * up).sum().backward()
        outs.append((out.output.detach().clone(),
                     {n: p.grad.clone() for n, p in m.named_parameters()}))
    (o_ref, g_ref), (o_grp, g_grp) = outs
    print(f'fp32 fwd max|d| {(o_grp - o_ref).abs().max().item():.3e}')
    worst = max(((g_grp[n] - g).abs().max().item() / max(g.abs().max().item(), 1e-8), n)
                for n, g in g_ref.items())
    print(f'fp32 grad worst rel {worst[0]:.3e} ({worst[1]})')

    for rows in (256, 512, 1024, 2048, 4096):
        x = torch.randn(rows, 768, device='cuda', dtype=torch.bfloat16)

        def make_step(m):
            def step():
                for p in m.parameters():
                    p.grad = None
                out = m(x)
                ((out.output.float().pow(2).mean()
                  + (out.aux_loss.float() if out.aux_loss is not None else 0))).backward()
            return step

        r = ab({'loop': make_step(loop), 'grouped': make_step(grouped)})
        print(f'rows={rows}: loop {r["loop"]:.2f} | grouped {r["grouped"]:.2f} '
              f'-> {r["loop"] / r["grouped"]:.2f}x')

    # bf16 数值（同一权重、同一路由应一致到 bf16 误差）
    x = torch.randn(512, 768, device='cuda', dtype=torch.bfloat16)
    outs = []
    for m in (loop, grouped):
        m.zero_grad(set_to_none=True)
        out = m(x)
        out.output.float().pow(2).mean().backward()
        outs.append((out.output.detach().float(), {n: p.grad.float().clone()
                                                   for n, p in m.named_parameters()}))
    (o1, g1), (o2, g2) = outs
    worst = max(((g2[n] - g).abs().max().item() / max(g.abs().max().item(), 1e-8), n)
                for n, g in g1.items())
    print(f'bf16 fwd max|d| {(o2 - o1).abs().max().item():.3e} | '
          f'grad worst rel {worst[0]:.3e} ({worst[1]})')


if __name__ == '__main__':
    main()
