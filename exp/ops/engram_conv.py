"""Fused Engram causal convolution: rmsnorm -> depthwise conv -> SiLU -> +residual.

The repo's Engram path materialises four buffers per branch:
``rmsnorm(v)``, the left-padded conv input, ``conv1d`` output and ``silu`` output
before adding ``v``.  This kernel performs the whole chain in one pass and never
materialises the conv output (the main memory cost at real scale).

Layout contract: ``v [..., L, D]`` (rows = product of leading dims), depthwise
``weight [D, 1, K]``, ``pad = (K - 1) * dilation`` (causal), ``out = silu(conv) + v``.
Forward is a custom Triton kernel; backward recomputes the cheap normed input
with native ops and uses autograd for the conv gradient (documented trade-off
for v1).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(v_ptr, w_ptr, out_ptr, rows, L, D, eps: tl.float32,
                PAD: tl.constexpr, DILATION: tl.constexpr, K: tl.constexpr,
                BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
                ADD_RESIDUAL: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_r = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, BLOCK_D)
    mask_t = t < L
    mask_d = d < D
    base = pid_r * L * D

    acc = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
    for k in range(0, K):
        src = t + k * DILATION - PAD
        valid = (src >= 0) & (src < L)
        ptr = v_ptr + base + src[:, None] * D + d[None, :]
        z = tl.load(ptr, mask=valid[:, None] & mask_d[None, :],
                    other=0.0).to(tl.float32)
        var = tl.sum(z * z, axis=1) / D
        rs = tl.rsqrt(var + eps)
        xh = z * rs[:, None]
        wk = tl.load(w_ptr + d * K + k, mask=mask_d, other=0.0).to(tl.float32)
        acc += xh * wk[None, :]

    sil = acc * tl.sigmoid(acc)
    if ADD_RESIDUAL:
        sil += tl.load(v_ptr + base + t[:, None] * D + d[None, :],
                       mask=mask_t[:, None] & mask_d[None, :],
                       other=0.0).to(tl.float32)
    tl.store(out_ptr + base + t[:, None] * D + d[None, :],
             sil.to(out_ptr.dtype.element_ty),
             mask=mask_t[:, None] & mask_d[None, :])


@torch.library.custom_op('exp_ops::engram_conv', mutates_args=())
def _engram_conv_op(v: torch.Tensor, weight: torch.Tensor, eps: float,
                    dilation: int, add_residual: bool) -> torch.Tensor:
    rows, L, D = v.shape
    K = weight.shape[-1]
    pad = (K - 1) * dilation
    out = torch.empty_like(v)
    block_t = 16
    block_d = min(1024, triton.next_power_of_2(D))
    grid = (triton.cdiv(L, block_t), rows)
    _fwd_kernel[grid](v, weight, out, rows, L, D, float(eps),
                      PAD=pad, DILATION=dilation, K=K, BLOCK_T=block_t,
                      BLOCK_D=block_d, ADD_RESIDUAL=add_residual, num_warps=4)
    return out


@_engram_conv_op.register_fake
def _engram_conv_fake(v, weight, eps, dilation, add_residual):
    return torch.empty_like(v)


class _FusedEngramConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, weight, eps, dilation, add_residual):
        # The kernel launch lives in an opaque custom op so `torch.compile`
        # does not trace the Triton body (Dynamo's Triton interpreter promotes
        # the fp32 loop accumulator to fp64 and aborts).
        out = _engram_conv_op(v, weight, float(eps), int(dilation),
                              bool(add_residual))
        ctx.save_for_backward(v, weight)
        ctx.eps = eps
        ctx.dilation = dilation
        ctx.add_residual = add_residual
        return out

    @staticmethod
    def backward(ctx, dy):
        v, weight = ctx.saved_tensors
        rows, L, D = v.shape
        K = weight.shape[-1]
        dil = ctx.dilation
        pad = (K - 1) * dil
        # All-native recompute (no torch.autograd.grad: it is a Dynamo graph
        # break inside a compiled region).  fp32 math, then cast back.
        v32 = v.detach().float()
        w32 = weight.detach().float()
        rs = torch.rsqrt(v32.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
        xhat = v32 * rs
        conv_in = xhat.transpose(1, 2)
        padded = torch.nn.functional.pad(conv_in, (pad, 0))
        conv = torch.nn.functional.conv1d(padded, w32, dilation=dil, groups=D)
        sig = torch.sigmoid(conv)
        dsilu = dy.float().transpose(1, 2) * sig * (1.0 + conv * (1.0 - sig))
        dw = torch.stack(
            [(dsilu * padded[:, :, k * dil:k * dil + L]).sum(dim=(0, 2))
             for k in range(K)], dim=-1).unsqueeze(1)
        dconv_in = torch.nn.functional.conv_transpose1d(
            dsilu, w32, dilation=dil, groups=D)[:, :, pad:]
        dxhat = dconv_in.transpose(1, 2)
        dv = rs * (dxhat - xhat * (dxhat * xhat).mean(dim=-1, keepdim=True))
        if ctx.add_residual:
            dv = dv + dy.float()
        return (dv.to(v.dtype), dw.to(weight.dtype), None, None, None)


def fused_engram_conv(v: torch.Tensor, weight: torch.Tensor, eps: float,
                      dilation: int, add_residual: bool = True) -> torch.Tensor:
    """``silu(causal depthwise conv(rmsnorm(v))) + v`` in one fused kernel."""
    if v.is_cuda:
        flat = v.reshape(-1, v.shape[-2], v.shape[-1])
        out = _FusedEngramConv.apply(flat, weight, eps, dilation, add_residual)
        return out.reshape(v.shape)
    return engram_conv_reference(v, weight, eps, dilation, add_residual)


def engram_conv_reference(v, weight, eps, dilation, add_residual=True):
    """Torch reference of the Engram causal conv chain."""
    D = v.shape[-1]
    K = weight.shape[-1]
    pad = (K - 1) * dilation
    flat = v.reshape(-1, v.shape[-2], D)
    xhat = torch.nn.functional.rms_norm(flat, (D,), None, eps)
    conv_in = xhat.transpose(1, 2)
    conv = torch.nn.functional.conv1d(
        torch.nn.functional.pad(conv_in, (pad, 0)), weight,
        dilation=dilation, groups=D)
    out = torch.nn.functional.silu(conv).transpose(1, 2)
    if add_residual:
        out = out + flat
    return out.reshape(v.shape)
