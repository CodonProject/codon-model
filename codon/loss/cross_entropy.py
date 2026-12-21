"""Chunked / fused-linear cross-entropy for large-vocabulary language-model training.

The standard ``F.cross_entropy(logits.view(-1, V), labels.view(-1))`` path
materialises a full ``[tokens, V]`` tensor for the softmax/log-softmax
intermediates (and, under autocast, an fp32 copy of all logits).  For long
sequences and 100k+ vocabularies that is the largest transient allocation in
the training step.  The helpers below process a bounded number of tokens at a
time; gradients still flow through every chunk, so results match the full CE
up to floating-point summation order.
"""

from typing import Optional

import torch
import torch.nn.functional as F


def _as_batched(logits: torch.Tensor, labels: torch.Tensor):
    """Normalise ``[N, V]`` / ``[B, T, V]`` inputs to batched form."""
    if logits.dim() == 2:
        if labels.dim() != 1:
            raise ValueError(
                f"labels must be 1-D for 2-D logits, got shape {tuple(labels.shape)}")
        return logits.unsqueeze(0), labels.unsqueeze(0), True
    if logits.dim() == 3:
        if labels.dim() != 2:
            raise ValueError(
                f"labels must be 2-D for 3-D logits, got shape {tuple(labels.shape)}")
        return logits, labels, False
    raise ValueError(
        f"logits must be 2-D [N, V] or 3-D [B, T, V], got shape {tuple(logits.shape)}")


def chunked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    shift: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """Token-chunked cross-entropy without a contiguous full-logits copy.

    Args:
        logits: ``[N, V]`` or ``[B, T, V]`` unnormalised logits.
        labels: ``[N]`` or ``[B, T]`` integer targets.
        ignore_index: Target value ignored in the loss and mean denominator.
        chunk_size: Maximum number of tokens evaluated in one chunk.
        shift: When True, use ``logits[..., :-1, :]`` against ``labels[..., 1:]``
            (causal-LM loss) and slice directly instead of flattening the
            non-contiguous shifted view into a copy.
        reduction: ``'mean'`` or ``'sum'``.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unsupported reduction {reduction!r}")
    logits, labels, _ = _as_batched(logits, labels)
    if shift:
        logits = logits[:, :-1, :]
        labels = labels[:, 1:]
    B, T, V = logits.shape
    if labels.shape != (B, T):
        raise ValueError(
            f"labels shape {tuple(labels.shape)} does not match logits {tuple(logits.shape)}")

    chunk = max(1, int(chunk_size))
    total = logits.new_zeros((), dtype=torch.float32)
    for b in range(B):
        start = 0
        while start < T:
            end = min(start + chunk, T)
            # logits[b] is a row slice of a [T, V] matrix: the [c, V] slice is
            # (view-)contiguous whenever the batch slice is contiguous, which
            # avoids the full shifted copy the old reshape(-1, V) produced.
            chunk_logits = logits[b, start:end, :]
            chunk_labels = labels[b, start:end]
            part = F.cross_entropy(
                chunk_logits, chunk_labels, ignore_index=ignore_index, reduction="sum")
            total = total + part.float()
            start = end

    if reduction == "sum":
        return total
    valid = (labels != ignore_index).sum().to(torch.float32)
    return total / valid.clamp(min=1.0)


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    shift: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """Chunked linear projection + cross-entropy (fused linear-CE).

    Computes ``F.cross_entropy(F.linear(hidden, weight, bias), labels)`` chunk
    by chunk so the full ``[tokens, V]`` logits tensor is never materialised.
    Useful when a model can expose its pre-projection hidden states.

    Args:
        hidden: ``[N, D]`` or ``[B, T, D]`` hidden states.
        weight: ``[V, D]`` LM-head weight.
        labels: ``[N]`` or ``[B, T]`` targets.
        bias: Optional ``[V]`` LM-head bias.
        Other arguments match :func:`chunked_cross_entropy`.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unsupported reduction {reduction!r}")
    hidden, labels, _ = _as_batched(hidden, labels)
    if shift:
        hidden = hidden[:, :-1, :]
        labels = labels[:, 1:]
    B, T, D = hidden.shape
    if weight.dim() != 2 or weight.shape[1] != D:
        raise ValueError(
            f"weight shape {tuple(weight.shape)} incompatible with hidden dim {D}")
    if labels.shape != (B, T):
        raise ValueError(
            f"labels shape {tuple(labels.shape)} does not match hidden {tuple(hidden.shape)}")

    chunk = max(1, int(chunk_size))
    total = hidden.new_zeros((), dtype=torch.float32)
    for b in range(B):
        start = 0
        while start < T:
            end = min(start + chunk, T)
            chunk_hidden = hidden[b, start:end, :]
            logits = F.linear(chunk_hidden, weight, bias)
            part = F.cross_entropy(
                logits, labels[b, start:end], ignore_index=ignore_index, reduction="sum")
            total = total + part.float()
            start = end

    if reduction == "sum":
        return total
    valid = (labels != ignore_index).sum().to(torch.float32)
    return total / valid.clamp(min=1.0)


__all__ = [
    "chunked_cross_entropy",
    "fused_linear_cross_entropy",
]
