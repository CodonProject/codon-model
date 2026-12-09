"""Chunked fused linear cross-entropy.

Why: with vocab 32k the LM head materialises ``[tokens, vocab]`` logits, and
``F.cross_entropy`` additionally materialises an fp32 softmax of the same shape.
At 8k tokens that is ~0.5 GB (logits) + ~1 GB (fp32 softmax) per micro-batch,
which dominates the activation budget of a 0.2-0.3B model on an 8 GB card.

`chunked_linear_ce` projects the hidden states to logits one token chunk at a
time, computes CE with a Triton kernel (one pass for log-sum-exp, one pass for
the softmax gradient, no fp32 softmax buffer), and recomputes the logits chunk
in the backward pass.  Peak memory is ``chunk x vocab`` instead of
``tokens x vocab``.  One kernel launch per chunk computes both the loss and the
dlogits, so the flat 1D chunking is already launch-optimal; a masked spatial (2D)
variant was prototyped and dropped for having the same launch count and extra
scatter complexity (see the development notes in the report).

The op is a drop-in replacement for
``F.cross_entropy(hidden @ weight.T, labels)`` when the head has no bias.
"""
import torch
import triton
import triton.language as tl

HAS_TRITON = True


@triton.jit
def _ce_kernel(logits_ptr, labels_ptr, loss_ptr, grad_ptr, T, V,
               BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    if row >= T:
        return
    base = row * V
    offs = tl.arange(0, BLOCK_V)

    running_max = -float('inf')
    running_sum = 0.0
    for v0 in range(0, V, BLOCK_V):
        x = tl.load(logits_ptr + base + v0 + offs).to(tl.float32)
        new_max = tl.maximum(running_max, tl.max(x))
        running_sum = (running_sum * tl.exp(running_max - new_max)
                       + tl.sum(tl.exp(x - new_max), axis=0))
        running_max = new_max

    label = tl.load(labels_ptr + row)
    target = tl.load(logits_ptr + base + label).to(tl.float32)
    log_z = running_max + tl.log(running_sum)
    tl.store(loss_ptr + row, log_z - target)

    inv = 1.0 / running_sum
    for v0 in range(0, V, BLOCK_V):
        idx = v0 + offs
        x = tl.load(logits_ptr + base + idx).to(tl.float32)
        g = tl.exp(x - running_max) * inv
        g = tl.where(idx == label, g - 1.0, g)
        tl.store(grad_ptr + base + idx, g.to(grad_ptr.dtype.element_ty))


def _ce_chunk(logits, labels, want_grad):
    """Per-row losses and (optionally) d loss / d logits for one flat chunk."""
    rows, vocab = logits.shape
    block_v = min(1024, triton.next_power_of_2(vocab))
    while vocab % block_v:
        block_v //= 2
    if block_v < 16:
        raise ValueError(f'vocab {vocab} is not supported (block size < 16)')
    loss = torch.empty(rows, device=logits.device, dtype=torch.float32)
    grad = torch.empty_like(logits) if want_grad else logits
    _ce_kernel[(rows,)](logits, labels, loss, grad, rows, vocab,
                        BLOCK_V=block_v, num_warps=4)
    return loss, grad


def _project(hidden, weight):
    return hidden @ weight.t()


class _ChunkedLinearCE(torch.autograd.Function):
    """Chunked linear + CE; memory is O(chunk x vocab), backward recomputes."""

    @staticmethod
    def forward(ctx, hidden, labels, weight, chunk, grad_scale):
        ctx.save_for_backward(hidden, labels, weight)
        ctx.chunk = int(chunk)
        ctx.grad_scale = float(grad_scale)
        tokens = hidden.shape[0]
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, tokens, ctx.chunk):
            stop = min(start + ctx.chunk, tokens)
            logits = _project(hidden[start:stop], weight)
            loss, _ = _ce_chunk(logits, labels[start:stop], want_grad=False)
            total = total + loss.sum()
        return total / tokens

    @staticmethod
    def backward(ctx, grad_out):
        hidden, labels, weight = ctx.saved_tensors
        tokens = hidden.shape[0]
        scale = float(grad_out) * ctx.grad_scale / tokens
        grad_w = torch.zeros_like(weight, dtype=torch.float32)
        grad_h = torch.empty_like(hidden)
        for start in range(0, tokens, ctx.chunk):
            stop = min(start + ctx.chunk, tokens)
            h = hidden[start:stop]
            logits = _project(h, weight)
            _, dlogits = _ce_chunk(logits, labels[start:stop], want_grad=True)
            dlogits = dlogits * scale
            grad_w += dlogits.t().float() @ h.float()
            grad_h[start:stop] = dlogits @ weight
        return grad_h, None, grad_w.to(weight.dtype), None, None


def chunked_linear_ce(hidden, labels, weight, chunk=2048, grad_scale=1.0):
    """Mean token CE over flat ``[tokens, D]`` hidden without full logits.

    Args:
        hidden: ``[tokens, hidden]`` (bf16 or fp32).
        labels: ``[tokens]`` int64 target ids.
        weight: ``[vocab, hidden]`` output-head weight (no bias).
        chunk: token chunk size; bounds peak logits memory.
        grad_scale: extra gradient scale, e.g. ``1 / grad_accum``.

    Returns:
        Scalar mean CE loss (fp32, 0-dim, differentiable).
    """
    if weight.is_cuda and hidden.is_cuda and HAS_TRITON and hidden.is_contiguous():
        return _ChunkedLinearCE.apply(hidden, labels, weight, chunk, grad_scale)
    return _torch_fallback(hidden, labels, weight, chunk, grad_scale)


def _torch_fallback(hidden, labels, weight, chunk, grad_scale):
    """Reference path (also used on CPU / non-Triton environments)."""
    tokens = hidden.shape[0]
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, tokens, chunk):
        stop = min(start + chunk, tokens)
        logits = _project(hidden[start:stop], weight)
        total = total + torch.nn.functional.cross_entropy(
            logits.float(), labels[start:stop], reduction='sum')
    loss = total / tokens
    if grad_scale != 1.0:
        loss = loss * grad_scale
    return loss


def linear_ce_reference(hidden, labels, weight):
    """Full-logits reference: plain fp32 CE over the entire projection."""
    logits = _project(hidden, weight)
    return torch.nn.functional.cross_entropy(logits.float(), labels)
