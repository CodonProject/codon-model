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

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installations
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _linear_ce_forward_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        loss_ptr,
        n_rows,
        vocab,
        dim,
        stride_hn,
        stride_hd,
        stride_wv,
        stride_wd,
        ignore_index,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        '''Streaming linear projection + cross-entropy loss (no logits materialised).

        Each program handles BLOCK_M token rows and walks the vocabulary in
        BLOCK_V tiles, keeping an online max/sum-exp per row plus the target
        logit. Only one [BLOCK_M, BLOCK_V] tile of logits exists at a time.
        '''
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < n_rows
        labels = tl.load(y_ptr + rows, mask=row_mask, other=ignore_index)
        valid = row_mask & (labels != ignore_index)

        m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        target_logit = tl.zeros([BLOCK_M], dtype=tl.float32)

        for start_v in range(0, vocab, BLOCK_V):
            cols = start_v + tl.arange(0, BLOCK_V)
            col_mask = cols < vocab
            acc = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
            for start_d in range(0, dim, BLOCK_D):
                ds = start_d + tl.arange(0, BLOCK_D)
                d_mask = ds < dim
                h = tl.load(
                    h_ptr + rows[:, None] * stride_hn + ds[None, :] * stride_hd,
                    mask=row_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w_ptr + cols[None, :] * stride_wv + ds[:, None] * stride_wd,
                    mask=col_mask[None, :] & d_mask[:, None],
                    other=0.0,
                )
                acc += tl.dot(h, w)
            if HAS_BIAS:
                b = tl.load(b_ptr + cols, mask=col_mask, other=0.0)
                acc += b[None, :].to(tl.float32)

            target_mask = (cols[None, :] == labels[:, None]) & valid[:, None]
            target_logit += tl.sum(tl.where(target_mask, acc, 0.0), axis=1)

            masked = tl.where(col_mask[None, :], acc, -float('inf'))
            block_max = tl.max(masked, axis=1)
            new_max = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - new_max)
            p = tl.where(col_mask[None, :], tl.exp(acc - new_max[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = new_max

        loss = tl.where(valid, m_i + tl.log(l_i) - target_logit, 0.0)
        tl.store(loss_ptr + rows, loss, mask=row_mask)


def _linear_ce_triton(hidden: torch.Tensor, weight: torch.Tensor,
                      bias: Optional[torch.Tensor], labels: torch.Tensor,
                      ignore_index: int) -> torch.Tensor:
    """Per-row summed cross-entropy via the fused Triton forward kernel."""
    n_rows, dim = hidden.shape
    vocab = weight.shape[0]
    if n_rows == 0:
        return hidden.new_zeros((), dtype=torch.float32)
    # Under autocast the model's hidden states are already in the compute
    # dtype while the tied embedding weight stays fp32: cast once per call so
    # tl.dot sees matching operand types.
    w = weight if weight.dtype == hidden.dtype else weight.to(hidden.dtype)
    b = bias
    if b is not None and b.dtype != hidden.dtype:
        b = b.to(hidden.dtype)
    loss_rows = torch.empty(n_rows, device=hidden.device, dtype=torch.float32)
    block_m = 16
    block_v = min(128, max(16, triton.next_power_of_2(vocab)))
    block_d = min(64, max(16, triton.next_power_of_2(dim)))
    grid = (triton.cdiv(n_rows, block_m),)
    _linear_ce_forward_kernel[grid](
        hidden, w, b if b is not None else hidden, labels, loss_rows,
        n_rows, vocab, dim,
        hidden.stride(0), hidden.stride(1),
        w.stride(0), w.stride(1),
        ignore_index,
        BLOCK_M=block_m, BLOCK_V=block_v, BLOCK_D=block_d,
        HAS_BIAS=b is not None,
        num_warps=4,
    )
    return loss_rows.sum()


class _LinearCrossEntropyFn(torch.autograd.Function):
    """Linear + CE with a fused streaming forward and recomputed backward.

    The forward never materialises ``[tokens, vocab]`` logits; the backward
    recomputes logits one chunk at a time and accumulates ``dW`` in fp32, so
    peak activation memory is ``chunk_size * vocab`` instead of
    ``tokens * vocab``.
    """

    @staticmethod
    def forward(ctx, hidden, weight, bias, labels, ignore_index, reduction,
                shift, chunk_size, use_triton):
        # hidden: [B, T, D], labels: [B, T]
        full_T = hidden.shape[1]
        if shift:
            hidden = hidden[:, :-1, :]
            labels = labels[:, 1:]
        B, T, D = hidden.shape
        h_flat = hidden.reshape(-1, D)
        if not h_flat.is_contiguous():
            h_flat = h_flat.contiguous()
        y_flat = labels.reshape(-1).contiguous()
        if y_flat.numel() != h_flat.shape[0]:
            raise ValueError(
                f'labels shape {tuple(labels.shape)} does not match hidden '
                f'{tuple(hidden.shape)}')

        total = h_flat.new_zeros((), dtype=torch.float32)
        if use_triton:
            total = _linear_ce_triton(h_flat, weight, bias, y_flat, ignore_index)
        else:
            # Mixed-dtype inputs do not go through autocast in the fallback:
            # cast the projection operands the same way the backward does.
            w_compute = weight if weight.dtype == h_flat.dtype else weight.to(h_flat.dtype)
            b_compute = bias
            if b_compute is not None and b_compute.dtype != h_flat.dtype:
                b_compute = b_compute.to(h_flat.dtype)
            n_tokens = h_flat.shape[0]
            chunk = max(1, int(chunk_size))
            for start in range(0, n_tokens, chunk):
                end = min(start + chunk, n_tokens)
                logits = F.linear(h_flat[start:end], w_compute, b_compute)
                part = F.cross_entropy(
                    logits.float(), y_flat[start:end],
                    ignore_index=ignore_index, reduction='sum')
                total = total + part.float()

        if reduction == 'mean':
            valid = (y_flat != ignore_index).sum().to(torch.float32)
            total = total / valid.clamp(min=1.0)

        ctx.save_for_backward(h_flat, weight, y_flat, bias) if bias is not None \
            else ctx.save_for_backward(h_flat, weight, y_flat)
        ctx.has_bias = bias is not None
        ctx.ignore_index = ignore_index
        ctx.reduction = reduction
        ctx.shift = shift
        ctx.chunk_size = chunk_size
        ctx.hidden_shape = (B, T, D)
        ctx.full_T = full_T
        ctx.input_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = None if bias is None else bias.dtype
        return total

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        if ctx.has_bias:
            h_flat, weight, y_flat, bias = saved
        else:
            h_flat, weight, y_flat = saved
            bias = None
        B, T, D = ctx.hidden_shape
        n_tokens = h_flat.shape[0]
        ignore_index = ctx.ignore_index
        chunk = max(1, int(ctx.chunk_size))

        # Under autocast the linear weight may be fp32 while hidden is
        # half-precision: mirror the forward cast for the recomputation.
        w_compute = weight if weight.dtype == h_flat.dtype else weight.to(h_flat.dtype)
        b_compute = bias
        if b_compute is not None and b_compute.dtype != h_flat.dtype:
            b_compute = b_compute.to(h_flat.dtype)

        grad_h = torch.empty_like(h_flat)
        grad_w = torch.zeros_like(weight, dtype=torch.float32)
        grad_b = torch.zeros_like(bias, dtype=torch.float32) if bias is not None else None

        valid = y_flat != ignore_index
        scale = grad_output.to(torch.float32)
        if ctx.reduction == 'mean':
            denom = valid.sum().to(torch.float32).clamp(min=1.0)
            scale = scale / denom

        for start in range(0, n_tokens, chunk):
            end = min(start + chunk, n_tokens)
            hc = h_flat[start:end]
            yc = y_flat[start:end]
            logits = F.linear(hc, w_compute, b_compute).float()
            if ctx.ignore_index is not None:
                ignore_mask = yc == ignore_index
            else:
                ignore_mask = torch.zeros_like(yc, dtype=torch.bool)
            # Softmax + (p - onehot) in place to keep the recompute cheap.
            logits.sub_(logits.max(dim=-1, keepdim=True).values)
            logits.exp_()
            logits.div_(logits.sum(dim=-1, keepdim=True).clamp(min=1e-30))
            row_idx = torch.arange(end - start, device=logits.device)
            safe_y = yc.clamp(min=0)
            logits[row_idx, safe_y] -= 1.0
            keep = (~ignore_mask).to(logits.dtype).unsqueeze(1) * scale
            logits.mul_(keep)
            dlogits = logits.to(h_flat.dtype)
            torch.mm(dlogits, w_compute, out=grad_h[start:end])
            grad_w += torch.mm(dlogits.t(), hc).float()
            if grad_b is not None:
                grad_b += logits.sum(dim=0)

        grad_h = grad_h.view(B, T, D)
        if ctx.shift:
            full_T = ctx.full_T
            padded = grad_h.new_zeros((B, full_T, D))
            padded[:, :-1] = grad_h
            grad_h = padded

        grad_b = None if grad_b is None else grad_b.to(ctx.bias_dtype)
        return (grad_h.to(ctx.input_dtype), grad_w.to(ctx.weight_dtype), grad_b,
                None, None, None, None, None, None)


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
    """Fused linear projection + cross-entropy.

    Computes ``F.cross_entropy(F.linear(hidden, weight, bias), labels)``
    without ever materialising the full ``[tokens, V]`` logits tensor.

    On CUDA with half/bfloat16 hidden states and Triton available, a streaming
    Triton kernel walks the vocabulary in tiles and accumulates the
    log-sum-exp online; backward recomputes logits per token chunk and
    accumulates the head-weight gradient in fp32. The same API also works on
    CPU (and for fp32/mixed-dtype inputs) through a chunked PyTorch fallback.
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
    hidden, labels, was_2d = _as_batched(hidden, labels)
    if weight.dim() != 2 or weight.shape[1] != hidden.shape[-1]:
        raise ValueError(
            f"weight shape {tuple(weight.shape)} incompatible with hidden dim {hidden.shape[-1]}")
    if labels.shape != hidden.shape[:2]:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} does not match hidden {tuple(hidden.shape)}")

    use_triton = (
        _HAS_TRITON
        and hidden.is_cuda
        and hidden.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (weight.dtype == hidden.dtype or torch.is_autocast_enabled())
        and (bias is None or bias.dtype in (torch.float16, torch.bfloat16, torch.float32))
        and not torch.compiler.is_compiling()
    )
    loss = _LinearCrossEntropyFn.apply(
        hidden, weight, bias, labels, ignore_index, reduction, shift,
        chunk_size, use_triton)
    return loss


__all__ = [
    "chunked_cross_entropy",
    "fused_linear_cross_entropy",
]
