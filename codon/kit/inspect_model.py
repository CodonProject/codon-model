"""On-demand diagnostics for ordinary PyTorch modules and Codon models."""

import dataclasses
import math
import statistics
import time
from contextlib import contextmanager

import torch

from codon.mixins._reductions import norms


def _shape(value):
    if torch.is_tensor(value):
        return tuple(value.shape)
    if dataclasses.is_dataclass(value):
        return {
            f.name: _shape(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if getattr(value, f.name) is not None
        }
    if isinstance(value, dict):
        return {k: _shape(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shape(x) for x in value]
    return None


@contextmanager
def _evaluate(model):
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


def summary(model, *args, **kwargs):
    """Count shared parameters once. Optional examples record all invocations."""
    rows, handles, seen = {}, [], set()

    def capture(module, inputs, keywords, output):
        rows[names[module]]["calls"].append(
            {"inputs": _shape(inputs), "kwargs": _shape(keywords), "output": _shape(output)}
        )

    names = {module: name for name, module in model.named_modules()}
    try:
        for module, name in names.items():
            params = [p for p in module.parameters(recurse=False) if id(p) not in seen]
            seen.update(map(id, params))
            rows[name] = dict(
                type=type(module).__name__,
                parameters=sum(p.numel() for p in params),
                trainable=sum(p.numel() for p in params if p.requires_grad),
                calls=[],
            )
            if args or kwargs:
                handles.append(module.register_forward_hook(capture, with_kwargs=True))
        if handles:
            with _evaluate(model):
                model(*args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    return rows


def check_shapes(model, *args, **kwargs):
    """Run on the supplied device. Pass a meta model and meta examples for dry runs."""
    with _evaluate(model):
        return _shape(model(*args, **kwargs))


def estimate_memory(model, optimizer=None, *, state_bytes_per_param=8, activation_bytes=0):
    """Static tensor bytes. An optimizer reports only its currently allocated state."""
    if state_bytes_per_param < 0 or activation_bytes < 0:
        raise ValueError("Byte counts must be non-negative")

    def size(tensors):
        return sum(t.numel() * t.element_size() for t in tensors)

    params = list(model.parameters())
    trainable = [p for p in params if p.requires_grad]
    if optimizer is None:
        state = sum(p.numel() for p in trainable) * state_bytes_per_param
    else:
        from torch.utils._pytree import tree_leaves

        tensors = {
            id(t): t
            for value in optimizer.state.values()
            for t in tree_leaves(value)
            if torch.is_tensor(t)
        }
        state = size(tensors.values())
    parts = dict(
        parameters=size(params),
        buffers=size(model.buffers()),
        gradients=size(trainable),
        optimizer=state,
        activations=activation_bytes,
    )
    return dict(parts, total=sum(parts.values()))


def check_gradients(model, *, small=0.0, large=math.inf):
    """Per-parameter gradient norms. Group device transfers to avoid per-layer syncs."""
    if not 0 <= small < large:
        raise ValueError("Expected 0 <= small < large")
    result, grads = {}, {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                result[name] = {"status": "missing", "norm": None}
            else:
                grads[name] = p.grad
    for name, norm in zip(grads, norms(grads.values())):
        if not math.isfinite(norm):
            status = "nonfinite"
        elif norm <= small:
            status = "small"
        elif norm >= large:
            status = "large"
        else:
            status = "ok"
        result[name] = {"status": status, "norm": norm}
    return result


def _devices(model, args, kwargs):
    from torch.utils._pytree import tree_leaves

    return {
        t.device
        for tensors in (model.parameters(), model.buffers(), tree_leaves((args, kwargs)))
        for t in tensors
        if torch.is_tensor(t) and t.is_cuda
    }


def benchmark(model, *args, warmup=5, iterations=30, batch_size=None, **kwargs):
    """Synchronized inference wall time. Inputs must be reusable across calls."""
    if iterations < 1 or warmup < 0:
        raise ValueError("Require positive iterations and non-negative warmup")
    devices = _devices(model, args, kwargs)

    def sync():
        for device in devices:
            torch.cuda.synchronize(device)

    samples = []
    with _evaluate(model):
        for _ in range(warmup):
            model(*args, **kwargs)
        sync()
        for _ in range(iterations):
            start = time.perf_counter()
            model(*args, **kwargs)
            sync()
            samples.append((time.perf_counter() - start) * 1000)
    samples.sort()
    result = dict(
        mean_ms=sum(samples) / iterations,
        median_ms=statistics.median(samples),
        p95_ms=samples[math.ceil(0.95 * iterations) - 1],
    )
    if batch_size is not None:
        result["samples_per_second"] = 1000 * batch_size / result["mean_ms"]
    return result


def profile(model, *args, **kwargs):
    """Return a torch.profiler trace for one inference call."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if _devices(model, args, kwargs):
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with (
        _evaluate(model),
        torch.profiler.profile(
            activities=activities, record_shapes=True, profile_memory=True, with_flops=True
        ) as trace,
    ):
        model(*args, **kwargs)
    return trace
