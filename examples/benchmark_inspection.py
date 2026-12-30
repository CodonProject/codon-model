"""Reproduce inspection and channel-first LayerNorm timings on the checked-out code."""
import argparse
import statistics
import time

import torch
from torch import nn

from codon.block import Stack
from codon.block.norm import LayerNorm


def median_ms(call, device, prepare=None, iterations=20):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    times = []
    for _ in range(iterations + 3):
        if prepare is not None:
            prepare()
        sync()
        start = time.perf_counter()
        call()
        sync()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times[3:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    print(torch.__version__, device, torch.get_num_threads(), "CPU threads")
    model = Stack([nn.Linear(256, 256) for _ in range(64)]).to(device)
    for param in model.parameters():
        param.grad = torch.ones_like(param)

    def invalidate():
        # A fresh gradient version prevents timing only the report cache.
        model[0].weight.grad.add_(0.001)

    for name, call in (
        ("issue", lambda: model.issue),
        ("grad_norm", lambda: model.grad_norm),
        ("check_gradients", model.check_gradients),
    ):
        print(f"{name} {median_ms(call, device, invalidate):.3f} ms")

    for shape in [(1, 128, 1600), (4, 512, 128)]:
        run_layernorm(shape, device)


def run_layernorm(shape, device):
    layer = LayerNorm(shape[1], channel_first=True).to(device)
    x = torch.randn(shape, device=device, requires_grad=True)
    grad = torch.randn_like(x)
    inputs = (x, *layer.parameters())

    def backward():
        torch.autograd.grad(layer(x), inputs, grad)

    with torch.no_grad():
        forward_ms = median_ms(lambda: layer(x), device)
    both_ms = median_ms(backward, device)
    print(f"LayerNorm {shape} forward {forward_ms:.3f} ms, forward+backward {both_ms:.3f} ms")


if __name__ == "__main__":
    main()
