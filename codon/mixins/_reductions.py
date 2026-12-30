"""Shared reductions for model inspections. Never densify sparse embeddings."""

import torch


def values(t):
    if t.is_meta:
        raise ValueError("Value diagnostics require materialized tensors, not meta tensors")
    if t.requires_grad:
        t = t.detach()
    if t.is_sparse:
        return t.coalesce().values()
    return t if t.layout == torch.strided else t.values()


def norms(tensors, order=2):
    """Return Python scalars in input order, batching kernels and host transfers."""
    groups = {}
    result = []
    for tensor in tensors:
        t = values(tensor)
        index = len(result)
        result.append(0.0)
        if not t.numel():
            continue
        if not (t.is_floating_point() or t.is_complex()):
            t = t.float()
        if order == float("inf") and t.device.type == "cpu":
            # CPU vector_norm(inf) is much slower than a vectorized max.
            result[index] = t.abs().amax().item()
            continue
        groups.setdefault((t.device, t.dtype), []).append((index, t))

    for (_, dtype), items in groups.items():
        indices, batch = zip(*items)
        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        try:
            reduced = torch._foreach_norm(batch, order, dtype=dtype)
        except (AttributeError, TypeError, NotImplementedError):
            reduced = [torch.linalg.vector_norm(t, order, dtype=dtype) for t in batch]
        for index, norm in zip(indices, torch.stack(reduced).tolist()):
            result[index] = norm
    return result
