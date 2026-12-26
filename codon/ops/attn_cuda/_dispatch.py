"""Shared dispatch guards for the forward-only Triton attention kernels.

The kernels in this package (GQA / HCA / CSA / MLA) are raw Triton launches:
they have no autograd, no export/meta support and only handle a fixed set of
dtypes and tiling-friendly dimensions. Keeping the eligibility logic here
means every caller (the mechanism blocks, tests, ad-hoc code) applies the same
contract instead of each duplicating a slightly different ``try/except``.
"""
import torch

from ..meta import is_exporting, is_meta

TRITON_ATTN_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def triton_dim_ok(dim: int) -> bool:
    """``tl.arange`` / ``tl.dot`` need a power-of-two dimension of at least 16."""
    return dim >= 16 and (dim & (dim - 1)) == 0


def triton_gqa_shape_ok(head_dim: int, num_heads: int, num_kv_heads: int) -> bool:
    return (
        triton_dim_ok(head_dim)
        and num_kv_heads > 0
        and num_heads >= num_kv_heads
        and num_heads % num_kv_heads == 0
    )


def triton_attention_eligible(
    q: torch.Tensor,
    *,
    use_triton: bool,
    output_attentions: bool = False,
    dropout: float = 0.0,
    allow_single_query: bool = False,
) -> bool:
    """Preconditions shared by every Triton attention fast path.

    - opt-in (``use_triton``) and CUDA; requires ``q_len > 1`` (prefill) unless
      the caller passes ``allow_single_query=True`` for a decode kernel;
    - never when attention weights are requested or dropout is active;
    - only fp16 / bf16 / fp32 (the kernel dtypes);
    - never when autograd is needed: the kernels are forward-only and would
      silently detach from the inputs, so training keeps the PyTorch path;
    - never during export / tracing: Triton cannot launch on meta/FakeTensors.
    """
    min_q_len = 1 if allow_single_query else 2
    if not use_triton or not q.is_cuda or q.size(-2) < min_q_len:
        return False
    if output_attentions or dropout:
        return False
    if q.dtype not in TRITON_ATTN_DTYPES:
        return False
    if torch.is_grad_enabled() and q.requires_grad:
        return False
    if is_exporting() or is_meta(q):
        return False
    return True


def check_forward_only(inputs, name: str) -> None:
    """Reject direct calls that would silently drop gradients."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        raise RuntimeError(
            f"{name} is a forward-only Triton kernel with no autograd; "
            "call it under torch.no_grad()/inference_mode() or use the "
            "PyTorch reference implementation when gradients are required"
        )


def check_no_tracing(tensor, name: str) -> None:
    """Reject direct calls on meta / FakeTensors or while exporting."""
    if is_exporting() or is_meta(tensor):
        raise RuntimeError(
            f"{name} cannot run while exporting / tracing (meta or FakeTensor input); "
            "use the PyTorch reference implementation instead"
        )
