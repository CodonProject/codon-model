# Audio Triton kernels

The codec enables three paths on compatible NVIDIA GPUs (compute capability 8.0+
with Triton). Unsupported shapes, CPU, export and compilation use the existing
operators. Set CODON_DISABLE_AUDIO_TRITON=1 to disable these audio paths.

* norm fuses channel-first LayerNorm, SiLU and optional residual addition.
* sphere projects the latent and optionally applies bounded tangent noise.
* upsample combines repeat and causal padding or history. Dense training
  convolution remains in PyTorch.

Three additional paths are opt-in because latency varies by chunk size and GPU.
The residual path fuses Transformer addition and normalization. The short conv
and attention paths require inference without gradients.

```python
from codon.ops.audio import audio_kernels

with audio_kernels():
    reference = model(x)
with audio_kernels("norm", "sphere", "upsample", "residual", "conv", "attention"):
    candidate = model(x)
```

For comparisons use eval mode and independent streaming states. Reset the RNG
when testing noise. The selector replaces the current set within its scope.

From the repository root run

```powershell
python -m pytest test/test_audio_triton.py -q
python -m research.benchmark_audio_kernels --audio start/ckpt/tiny_audio_codec/samples/step_00000323/original.wav
```

Use --checkpoint and --audio to select other files. The benchmark loads raw
weights, warms each case and reverses case order between rounds. It reports
synchronized wall time for a one-second BF16 forward and backward pass
(L1 plus 0.03 spectral loss, no optimizer or data loading), then FP32 streaming
at 320 and 640 samples per chunk. It skips the first chunk of each stream.
Check p95 against the 20 or 40 ms audio budget before choosing a chunk size.

