"""Run from the repository root with python -m research.benchmark_audio_kernels."""
import argparse
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
from codon.block.vae import align_reconstruction
from codon.data.audio import load_audio
from codon.loss.audio import spectral_loss
from codon.ops.audio import audio_kernels
from codon.ops.audio._dispatch import eligible
from start.tiny_audio_codec import TinyAudioCodec


def measure(label, run, rounds):
    cases = {
        "reference": audio_kernels,
        "default": nullcontext,
        "all": lambda: audio_kernels("norm", "sphere", "upsample", "residual", "conv", "attention"),
    }
    samples = {name: [] for name in cases}
    for i in range(rounds + 1):
        for name in (reversed(cases) if i % 2 else cases):
            with cases[name]():
                torch.manual_seed(42)
                torch.cuda.synchronize()
                timings = []
                for step in run():
                    start = perf_counter()
                    step()
                    torch.cuda.synchronize()
                    timings.append(1000 * (perf_counter() - start))
                if i:
                    samples[name].extend(timings[1:])
    for name, values in samples.items():
        median, tail = np.percentile(values, [50, 95])
        print(f"{label} {name} n={len(values)} median={median:.3f} ms p95={tail:.3f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="start/ckpt/tiny_audio_codec/last.pt")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    wav = load_audio(args.audio, sample_rate=16000, num_samples=16000)
    x = wav[..., :16000].unsqueeze(0).contiguous().cuda()
    if x.shape != (1, 1, 16000) or args.rounds < 1:
        parser.error("Need at least one second of audio and one round")
    if not eligible(x, "norm"):
        parser.error("Audio Triton kernels unavailable or disabled")
    model = TinyAudioCodec.from_checkpoint(args.checkpoint, "cuda", use_ema=False)

    def micro():
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, t = align_reconstruction(model(x).reconstruction, x, 320)
            loss = torch.nn.functional.l1_loss(y, t) + .03 * spectral_loss(y, t)
        loss.backward()

    model.train()
    measure("BF16 forward+backward", lambda: [micro] * 6, args.rounds)
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        for size in (320, 640):
            def stream():
                state = model.init_state(1)
                for chunk in x.split(size, -1):
                    yield lambda chunk=chunk: model.forward_chunk(chunk, state)

            measure(f"FP32 {size}", stream, args.rounds)


if __name__ == "__main__":
    main()
