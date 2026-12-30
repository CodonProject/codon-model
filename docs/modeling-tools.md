# Quick modeling and performance checks

Use `CoreModel` when a PyTorch module needs device, parameter and inspection
helpers. `BasicModel` extends it with the existing initialization, serialization,
training and other helpers. Either class can be mixed with ordinary PyTorch
modules. Functions in `codon.kit.inspect_model` also accept an ordinary module.

## Compose a stack

```python
import torch
from torch import nn
from codon.block import RMSNorm, Stack

model = Stack.from_factory(
    lambda i: nn.Sequential(nn.Linear(32, 32), nn.SiLU()),
    depth=4, checkpoint_layers=[1, 3], final_norm=RMSNorm(32),
)
model.replace_layer(2, nn.Linear(32, 32))
model.initialize("xavier")
x = torch.randn(2, 8, 32)
print(model.check_shapes(x)["output"])
print(model.summary(x)["layers.0.0"])
print(model.estimate_memory(state_bytes_per_param=8))
out = model(x, output_hidden_states=True)
out.output.square().mean().backward()
print(model.check_gradients(small=1e-8, large=100))
print(model.benchmark(x, batch_size=2))
print(model.profile(x).key_averages().table(row_limit=10))
```

* The factory receives a zero-based index. With `share_weights=True` it runs once
  and reuses one layer, including its buffers. Replacing a layer updates the
  call signature plan. Build or update your optimizer after replacement.
* `checkpoint_layers(indices)` selects whole calls for non-reentrant activation
  checkpointing during training. Pass an empty sequence to clear the selection.
  Do not replay mutable caches or combine this with inner checkpointing for
  the same computation. Hidden states retained for inspection consume memory.
* `initialize` supports normal, transformer, xavier, kaiming, orthogonal and zero.
  The transformer preset uses normal weights and zero biases. To scale residual
  projections, supply their module paths and an explicit multiplier, e.g.
  `model.initialize("transformer", residual_names=["layers.2"], residual_scale=0.5)`.
  Shared parameters are initialized and scaled once. The older `init_weights`
  hook remains available for custom modules.
* A summary without input only counts parameters. With input it records each
  invocation and restores training flags. Shape checks run on the supplied
  device. Construct model and examples inside `with torch.device("meta")` for
  a dry run. Inspection calls can still mutate stateful inputs.
* Memory estimates count parameters, buffers and expected gradients. Pass an
  optimizer after its first step to measure its tensor state, or choose
  `state_bytes_per_param`. Include a measured `activation_bytes` if available.
  The sum excludes allocator overhead and kernel workspaces.
* Benchmarks report synchronized inference wall time after warmup. Profile
  captures one evaluation forward. Use repeatable inputs without growing caches.

## Inspect training gradients

After backward and before zeroing gradients, use `model.issue` for a report of
NaN and Inf parameters, NaN and Inf gradients and unused trainable parameters.
An Inf-only gradient marks the report unhealthy. A model without any training
gradients does not mark every parameter unused. Use `model.check_gradients()`
to list missing gradients even before the first backward pass.

`model.grad_norm` returns the global L2 norm. Sparse COO embedding gradients
are coalesced before measuring, so repeated indices contribute their sum.
The stored gradient stays sparse. Diagnostics group reductions by device and
dtype and return Python values, so they synchronize devices. Use them outside
compiled or captured steps. Meta models support shape and storage checks,
but gradient values require materialized tensors.

Run `python -m examples.benchmark_inspection --device cuda` or select
`--device cpu` to time a 64-layer stack. Each measurement changes a gradient
before starting the timer to avoid reporting a cache hit. The script also
times channel-first LayerNorm forward and forward plus backward separately.

## Backends and streaming

`MultiHeadAttention(..., backend="auto")` uses the existing dispatch policy.
`torch` selects explicit attention, `sdpa` requires PyTorch SDPA, and `triton`
requires compatible inference inputs. The legacy `use_triton=True` still allows
fallback under auto. These switches concern the attention calculation. Projection,
normalization and RoPE have their own optimizations. Use `layer.explain_backend(x)`
to check likely eligibility before projection. The actual mask, cache and projected
dtype still matter.

`RMSNorm(..., backend="auto")` keeps the PyTorch path. Explicit `triton` uses
the residual kernel without loading an update. Set `CODON_TUNE_RMSNORM=1` to
benchmark warp counts on first use. Triton versions supporting cache_results can
reuse measurements on disk. Tuning is disabled during CUDA graph capture.

For KV-only stacks use `cache = model.alloc_cache(static_capacity=512)` in
inference mode. Buffers are allocated on the first write with the requested
capacity. Overflow raises instead of resizing a captured buffer. The decoder
graph helper caches by position and input shape. Reusing a given position is
what amortizes graph creation. Bound the number of graphs with `max_graphs`.

Run `python -m examples.benchmark_modeling` on a CUDA machine with Triton. It
checks outputs and alternates reference and candidate timings for RMSNorm,
residual fusion, rotary embedding, linear cross entropy and fixed-position
decode graph replay. The cross-entropy comparison covers only forward execution.
Graph setup and first-use compilation are excluded. Results depend on shape,
dtype, device and load. Use `python -X utf8 -m pytest test/test_modeling_tools.py`
to check gradients, meta inputs, static caches and the triangular solver.
