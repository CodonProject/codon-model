"""Model-level training step: grouped_train on/off (and with sub-layer compile)."""
import copy
import sys

import torch
import torch.nn as nn

sys.path.insert(0, '.')

from codon.exp.block.hyper_lastest import HyperStack

VOCAB, DIM = 8192, 768
STACK = dict(num_blocks=2, dim=DIM, num_heads=8, num_kv_heads=2, num_streams=4, num_kda=3,
             kda_head_k_dim=128, kda_expand_v=1.0, moe_top_k=2, moe_num_experts=8,
             moe_num_shared_experts=1, moe_hidden_features=2048, gqa_ffn='moe',
             value_residual='learnable', dynamic=True, dropout=0.0)


class LM(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.stack = HyperStack(**STACK, **kw)
        self.head = nn.Linear(DIM, VOCAB, bias=False)

    def forward(self, ids):
        h = self.stack(hidden_states=self.embed(ids)).output
        return self.head(h)


def set_grouped(model, flag):
    for m in model.modules():
        if hasattr(m, 'grouped_train'):
            m.grouped_train = flag
    return model


def ab(pairs, warmup=2, iters=6):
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
    base = LM().cuda().bfloat16().train()
    opt = torch.optim.AdamW(base.parameters(), lr=1e-4, fused=True)
    print(f'params {sum(p.numel() for p in base.parameters()) / 1e6:.1f}M')
    loop = set_grouped(copy.deepcopy(base), False)
    grp = set_grouped(copy.deepcopy(base), True)

    for L in (128, 256, 512):
        ids = torch.randint(0, VOCAB, (1, L), device='cuda')

        def make(m, o):
            def step():
                o.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = m(ids)
                    loss = logits.float().pow(2).mean()
                loss.backward()
                o.step()
            return step

        ol = torch.optim.AdamW(loop.parameters(), lr=1e-4, fused=True)
        og = torch.optim.AdamW(grp.parameters(), lr=1e-4, fused=True)
        r = ab({'loop': make(loop, ol), 'grouped': make(grp, og)})
        print(f'L={L} (rows={4 * L}): loop {r["loop"]:.2f} | grouped {r["grouped"]:.2f} '
              f'-> {r["loop"] / r["grouped"]:.2f}x')

    comp = LM(compile_train=True).cuda().bfloat16().train()
    set_grouped(comp, True)
    oc = torch.optim.AdamW(comp.parameters(), lr=1e-4, fused=True)
    for L in (128, 256):
        ids = torch.randint(0, VOCAB, (1, L), device='cuda')

        def step():
            oc.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = comp(ids).float().pow(2).mean()
            loss.backward()
            oc.step()

        print(f'compile_train + grouped L={L}: {ab({"c": step})["c"]:.2f} ms')
    failed = [i for block in comp.stack.blocks for i, layer in enumerate(block.layers)
              if getattr(layer, '_compile_train_failed', False)]
    print(f'fallback layers: {failed}')


if __name__ == '__main__':
    main()
