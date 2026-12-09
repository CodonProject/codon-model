"""Fused SwiGLU activation.

``SwiGLU.forward`` currently does ``torch.split`` -> ``F.silu`` -> multiply,
materialising three elementwise passes.  This kernel does it in one pass and
provides an analytic backward, halving the element-wise reads/writes of the
MLP activation.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(x_ptr, out_ptr, rows, H, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    up = tl.load(x_ptr + row * 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(x_ptr + row * 2 * H + H + offs, mask=mask,
                   other=0.0).to(tl.float32)
    sil = gate * tl.sigmoid(gate)
    tl.store(out_ptr + row * H + offs, (up * sil).to(out_ptr.dtype.element_ty),
             mask=mask)


@triton.jit
def _bwd_kernel(dout_ptr, x_ptr, dx_ptr, rows, H, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    up = tl.load(x_ptr + row * 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(x_ptr + row * 2 * H + H + offs, mask=mask,
                   other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    sil = gate * sig
    # d/dg [g*sigmoid(g)] = sig*(1 + g*(1-sig))
    dsil = sig * (1.0 + gate * (1.0 - sig))
    tl.store(dx_ptr + row * 2 * H + offs, (dout * sil).to(dx_ptr.dtype.element_ty),
             mask=mask)
    tl.store(dx_ptr + row * 2 * H + H + offs,
             (dout * up * dsil).to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        rows, two_h = x.shape
        H = two_h // 2
        out = torch.empty(rows, H, device=x.device, dtype=x.dtype)
        block = min(1024, triton.next_power_of_2(H))
        _fwd_kernel[(rows,)](x, out, rows, H, BLOCK=block, num_warps=4)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, dout):
        (x,) = ctx.saved_tensors
        rows, two_h = x.shape
        H = two_h // 2
        dx = torch.empty_like(x)
        block = min(1024, triton.next_power_of_2(H))
        _bwd_kernel[(rows,)](dout.contiguous(), x, dx, rows, H, BLOCK=block,
                             num_warps=4)
        return (dx,)


def fused_swiglu(x: torch.Tensor) -> torch.Tensor:
    """``first_half * silu(second_half)`` for ``x [..., 2 * H]``."""
    if x.is_cuda and x.shape[-1] % 2 == 0:
        flat = x.reshape(-1, x.shape[-1])
        return _FusedSwiGLU.apply(flat).reshape(*x.shape[:-1], x.shape[-1] // 2)
    return swiglu_reference(x)


def swiglu_reference(x):
    up, gate = torch.split(x, x.shape[-1] // 2, dim=-1)
    return up * torch.nn.functional.silu(gate)
