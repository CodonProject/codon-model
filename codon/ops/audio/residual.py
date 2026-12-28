"""Pre-norm transformer residual + affine LayerNorm in one pass."""
import torch
from ._dispatch import eligible, triton, tl


if triton is not None:
    @triton.jit
    def _add_layernorm(X, Update, W, B, R, Y, Stats, scale, eps,
                       D: tl.constexpr, BLOCK: tl.constexpr, SAVE: tl.constexpr):
        row = tl.program_id(0)
        c = tl.arange(0, BLOCK)
        idx = row * D + c
        mask = c < D
        x = tl.load(X + idx, mask, 0.)
        u = tl.load(Update + idx, mask, 0.)
        r = (x + (u * scale).to(Update.dtype.element_ty)).to(X.dtype.element_ty)
        tl.store(R + idx, r, mask)
        mu = tl.sum(r.to(tl.float32), 0) / D
        d = tl.where(mask, r.to(tl.float32) - mu, 0.)
        inv = tl.rsqrt(tl.sum(d * d, 0) / D + eps)
        w = tl.load(W + c, mask, 0.).to(tl.float32)
        b = tl.load(B + c, mask, 0.).to(tl.float32)
        tl.store(Y + idx, d * inv * w + b, mask)
        if SAVE:
            tl.store(Stats + 2 * row, mu)
            tl.store(Stats + 2 * row + 1, inv)


class _AddLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, u, w, b, scale, eps):
        d = x.shape[-1]
        rows = x.numel() // d
        r, y = torch.empty_like(x), torch.empty_like(x)
        save = any(ctx.needs_input_grad)
        stats = torch.empty((rows, 2), device=x.device, dtype=torch.float32) if save else None
        with torch.cuda.device(x.device):
            _add_layernorm[(rows,)](x, u, w, b, r, y, stats, scale, eps, d,
                                    triton.next_power_of_2(d), save, num_warps=2)
        ctx.save_for_backward(r, w, b, stats)
        ctx.scale = scale
        return r, y

    @staticmethod
    def backward(ctx, dr, dy):
        r, w, b, stats = ctx.saved_tensors
        shape = (*r.shape[:-1], 1)
        mu, inv = (v.contiguous().view(shape) for v in stats.unbind(1))
        # Reuse the native reduction for parameter gradients.
        dx, dw, db = torch.ops.aten.native_layer_norm_backward(
            dy.contiguous(), r, [r.size(-1)], mu, inv, w, b, [True, True, True])
        dx = dx + dr
        return dx, dx * ctx.scale, dw, db, None, None


def add_layernorm(x, update, norm, scale):
    if (eligible(x, "residual") and x.shape == update.shape and x.is_contiguous()
            and update.is_contiguous() and x.dtype == update.dtype
            and x.device == update.device and x.shape[-1] <= 2048
            and not norm.channel_first and not torch.is_autocast_enabled("cuda")
            and (not torch.is_grad_enabled() or x.dtype == torch.float32)
            and all(v.shape == (x.shape[-1],) and v.is_contiguous()
                    and v.device == x.device and v.dtype == x.dtype for v in (norm.weight, norm.bias))):
        return _AddLayerNorm.apply(x, update, norm.weight, norm.bias, float(scale), norm.eps)
    hidden = x + scale * update
    return hidden, norm(hidden)

