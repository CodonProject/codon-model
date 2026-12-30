"""Run with python -m examples.benchmark_modeling. Requires CUDA and Triton."""

import os
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from codon.block import RMSNorm, Stack, DecoderLayer
from codon.exp.decode_graph import DecodeGraph
from codon.loss.cross_entropy import fused_linear_cross_entropy
from codon.ops.residual_norm import fused_add_rmsnorm
from codon.ops.rope import fused_rope


def compare(label, reference, candidate, *, atol=0.03):
    a, b = reference(), candidate()
    torch.testing.assert_close(a, b, atol=atol, rtol=0.015)
    for _ in range(5):
        reference()
        candidate()
    torch.cuda.synchronize()
    samples = [[], []]
    calls = [reference, candidate]
    for i in range(40):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            calls[j]()
            torch.cuda.synchronize()
            samples[j].append((perf_counter() - start) * 1e6)
    print(f"{label:<26} {median(samples[0]):9.1f} {median(samples[1]):9.1f}")


@torch.no_grad()
def main():
    torch.manual_seed(42)
    print(torch.cuda.get_device_name())
    print("Median microseconds        reference candidate")
    dtype = torch.bfloat16
    x = torch.randn(2, 512, 512, device="cuda", dtype=dtype)
    y = torch.randn_like(x)
    norm = RMSNorm(512).to(x)
    opt = RMSNorm(512, backend="triton").to(x)
    compare("RMSNorm", lambda: norm(x), lambda: opt(x))

    def add_norm():
        z = x + y
        return z, norm(z)

    compare("Add + RMSNorm", add_norm, lambda: fused_add_rmsnorm(x, y, norm.gamma), atol=0.05)
    q = x.reshape(2, 8, 512, 64)
    angles = torch.randn(512, 64, device="cuda", dtype=dtype)
    cos, sin = angles.cos(), angles.sin()

    def rotary():
        a, b = q.chunk(2, -1)
        return q * cos + torch.cat((-b, a), -1) * sin

    compare("RoPE", rotary, lambda: fused_rope(q, cos, sin))
    w = torch.randn(8192, 512, device="cuda", dtype=dtype) * 0.02
    labels = torch.randint(8192, (2, 512), device="cuda")
    compare(
        "Linear + CE forward",
        lambda: F.cross_entropy(F.linear(x, w).flatten(0, 1).float(), labels.flatten()),
        lambda: fused_linear_cross_entropy(x, w, labels).float(),
        atol=0.002,
    )

    model = Stack([DecoderLayer(model_dim=512, num_heads=8, num_kv_heads=2, dropout=0.0, idx=0)])
    model.to(x).eval()
    cache = model.alloc_cache(static_capacity=17)
    model(x[:, :16], past_key_values=cache)
    graph = DecodeGraph(model, cache, max_graphs=1)
    token = x[:, 16:17].contiguous()

    def eager():
        cache[0].set_length(16)
        return model(token, past_key_values=cache, embedding_start=16).output

    compare("Decode graph replay", eager, lambda: graph.step(token, 16).output)
    print("RMSNorm tuning", os.getenv("CODON_TUNE_RMSNORM", "0"))


if __name__ == "__main__":
    main()
