"""KDA chunk op: fwd vs fwd+bwd timing (training shapes)."""
import sys
import time

import torch

sys.path.insert(0, '.')

from codon.ops.attn_cuda.kda import chunk_kimi_delta_rule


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
    torch.manual_seed(0)
    B, H, Dk, Dv = 1, 8, 128, 128
    for L in (512, 1024):
        q = torch.randn(B, H, L, Dk, device='cuda', dtype=torch.bfloat16)
        k = torch.randn(B, H, L, Dk, device='cuda', dtype=torch.bfloat16)
        v = torch.randn(B, H, L, Dv, device='cuda', dtype=torch.bfloat16)
        beta = torch.rand(B, H, L, device='cuda', dtype=torch.bfloat16)
        g = -torch.rand(B, H, L, Dk, device='cuda', dtype=torch.bfloat16)
        for t in (q, k, v, beta, g):
            t.requires_grad_(True)

        with torch.no_grad():
            t_fwd = bench(lambda: chunk_kimi_delta_rule(q, k, v, beta, g))

        def fb():
            for t in (q, k, v, beta, g):
                t.grad = None
            o, S = chunk_kimi_delta_rule(q, k, v, beta, g)
            (o.float().pow(2).mean() + S.float().pow(2).mean() * 0.01).backward()

        t_all = bench(fb)
        print(f'L={L}: fwd {t_fwd:.2f} ms, fwd+bwd {t_all:.2f} ms, bwd {t_all - t_fwd:.2f} ms')


if __name__ == '__main__':
    main()
