"""Causal Conv1d staging. Keep dense convolution and its gradients in cuDNN."""
import torch
from ._dispatch import eligible, triton, tl


if triton is not None:
    @triton.jit
    def _pack(X, H, Full, T, HS0, HS1, C: tl.constexpr, PAD: tl.constexpr,
              SCALE: tl.constexpr, HISTORY: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(1)
        pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        src = pos - PAD
        mask = pos < T * SCALE + PAD
        v = tl.load(X + row * T + tl.maximum(src, 0) // SCALE, mask & (src >= 0), 0.)
        if HISTORY:
            h = tl.load(H + row // C * HS0 + row % C * HS1 + pos, pos < PAD, 0.)
            v = tl.where(pos < PAD, h, v)
        tl.store(Full + row * (T * SCALE + PAD) + pos, v, mask)

    @triton.jit
    def _unpack(DY, DX, T, PAD: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(1)
        t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        s = tl.arange(0, SCALE)
        pos = row * (T * SCALE + PAD) + PAD + t[:, None] * SCALE + s[None, :]
        g = tl.load(DY + pos, t[:, None] < T, 0.).to(tl.float32)
        tl.store(DX + row * T + t, tl.sum(g, 1), t < T)

    @triton.jit
    def _short_conv(X, W, Bias, Y, T, C: tl.constexpr, O: tl.constexpr, K: tl.constexpr,
                    BT: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr):
        # Single batch only. Form im2col tiles in registers for short decoder blocks.
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        o = tl.program_id(1) * BO + tl.arange(0, BO)
        acc = tl.zeros((BT, BO), tl.float32)
        for i in range(0, tl.cdiv(C * K, BK)):
            k = i * BK + tl.arange(0, BK)
            off = (k // K) * (T + K - 1) + k % K
            x = tl.load(X + t[:, None] + off[None, :], (t[:, None] < T) & (k[None, :] < C*K), 0.)
            w = tl.load(W + o[None, :] * (C*K) + k[:, None], (o[None, :] < O) & (k[:, None] < C*K), 0.)
            acc = tl.dot(x, w, acc, input_precision="ieee")
        if Bias is not None:
            acc += tl.load(Bias + o, o < O, 0.).to(tl.float32)[None, :]
        tl.store(Y + o[None, :] * T + t[:, None], acc, (t[:, None] < T) & (o[None, :] < O))


class _CausalInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, history, pad, scale):
        b, c, t = x.shape
        full = x.new_empty((b, c, t * scale + pad))
        h0, h1 = history.stride()[:2] if history is not None else (0, 0)
        block = min(512, max(32, triton.next_power_of_2(t * scale + pad)))
        with torch.cuda.device(x.device):
            _pack[(triton.cdiv(t * scale + pad, block), b * c)](
                x, history, full, t, h0, h1, c, pad, scale, history is not None,
                block, num_warps=1 if block <= 128 else 4)
        ctx.params = pad, scale, t
        return full

    @staticmethod
    def backward(ctx, grad):
        pad, scale, t = ctx.params
        if scale == 1:
            return grad[..., pad:], None, None, None
        b, c = grad.shape[:2]
        dx = grad.new_empty((b, c, t))
        with torch.cuda.device(grad.device):
            _unpack[(triton.cdiv(t, 128), b * c)](grad.contiguous(), dx, t, pad, scale, 128)
        return dx, None, None, None


def try_pack(x, history, pad, scale):
    if (x.ndim != 3 or scale not in (1, 2, 4, 8) or not x.is_contiguous()
            or not eligible(x, "upsample" if scale > 1 else "conv")
            or x.shape[0] * x.shape[1] > 65535):
        return None
    if history is not None and (history.shape != (*x.shape[:2], pad) or history.requires_grad
                                or history.device != x.device or history.dtype != x.dtype
                                or history.stride(2) != 1):
        return None
    return _CausalInput.apply(x, history, pad, scale)


def try_short_conv(full, conv):
    if (torch.is_grad_enabled() or not eligible(full, "conv") or full.size(0) != 1
            or torch.is_autocast_enabled("cuda") or not full.is_contiguous()
            or conv.groups != 1 or conv.stride != (1,) or conv.dilation != (1,)
            or conv.padding != (0,) or conv.kernel_size[0] not in (3, 8)
            or conv.weight.dtype != full.dtype or not conv.weight.is_contiguous()
            or conv.weight.device != full.device or conv.in_channels != full.size(1)
            or (conv.bias is not None and (not conv.bias.is_contiguous() or conv.bias.device != full.device))):
        return None
    o, c, k = conv.weight.shape
    t = full.shape[-1] - k + 1
    if not 0 < t <= 80:
        return None
    out = full.new_empty((1, o, t))
    with torch.cuda.device(full.device):
        _short_conv[(triton.cdiv(t, 16), triton.cdiv(o, 32))](
            full, conv.weight, conv.bias, out, t, c, o, k, 16, 32, 32, num_warps=2)
    return out

