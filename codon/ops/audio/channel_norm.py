"""Channel-first LayerNorm + SiLU (+ scaled residual) directly on [B,C,T]."""
import torch
from ._dispatch import eligible, triton, tl


if triton is not None:
    @triton.jit
    def _normalize(X, off, valid, C: tl.constexpr, eps):
        x = tl.load(X + off, valid, 0.).to(tl.float32)
        mean = tl.sum(x, 0) / C
        d = tl.where(valid, x - mean[None, :], 0.)
        inv = tl.rsqrt(tl.sum(d * d, 0) / C + eps)
        return d * inv[None, :], inv

    @triton.jit
    def _norm_silu(X, W, B, R, Y, T, eps, scale, C: tl.constexpr, BC: tl.constexpr,
                   BT: tl.constexpr, ADD: tl.constexpr):
        c = tl.arange(0, BC)
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        off = (tl.program_id(1) * C + c[:, None]) * T + t[None, :]
        valid = (c[:, None] < C) & (t[None, :] < T)
        z, _ = _normalize(X, off, valid, C, eps)
        w = tl.load(W + c, c < C, 0.).to(X.dtype.element_ty)
        b = tl.load(B + c, c < C, 0.).to(X.dtype.element_ty)
        a = (z.to(X.dtype.element_ty) * w[:, None] + b[:, None]).to(X.dtype.element_ty)
        y = a * tl.sigmoid(a.to(tl.float32)).to(X.dtype.element_ty)
        if ADD:
            y = tl.load(R + off, valid, 0.) + (scale * y).to(X.dtype.element_ty)
        tl.store(Y + off, y, valid)

    @triton.jit
    def _norm_silu_backward(X, W, B, DY, DX, PART, T, eps, scale,
                            C: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr):
        c = tl.arange(0, BC)
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        off = (tl.program_id(1) * C + c[:, None]) * T + t[None, :]
        valid = (c[:, None] < C) & (t[None, :] < T)
        z, inv = _normalize(X, off, valid, C, eps)
        w = tl.load(W + c, c < C, 0.).to(X.dtype.element_ty)
        b = tl.load(B + c, c < C, 0.).to(X.dtype.element_ty)
        a = (z.to(X.dtype.element_ty) * w[:, None] + b[:, None]).to(X.dtype.element_ty)
        s = tl.sigmoid(a.to(tl.float32)).to(X.dtype.element_ty)
        dy = (tl.load(DY + off, valid, 0.) * scale).to(X.dtype.element_ty)
        da = (dy * s * (1. + a * (1. - s))).to(X.dtype.element_ty)
        h = (da * w[:, None]).to(tl.float32)
        dx = (h - (tl.sum(h, 0) / C)[None, :] - z * (tl.sum(h * z, 0) / C)[None, :]) * inv[None, :]
        tl.store(DX + off, dx, valid)
        # Reduce over time tiles first. No atomics or per-sample C*T weight gradients.
        row = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
        dw = tl.sum((da * z.to(X.dtype.element_ty)).to(tl.float32), 1)
        tl.store(PART + row * 2 * C + c, dw, c < C)
        tl.store(PART + row * 2 * C + C + c, tl.sum(da.to(tl.float32), 1), c < C)


class _NormSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, residual, eps, scale):
        b, c, t = x.shape
        bc = triton.next_power_of_2(c)
        bt = min(32, 8192 // bc)
        grid = (triton.cdiv(t, bt), b)
        out = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _norm_silu[grid](x, weight, bias, residual, out, t, eps, scale,
                             c, bc, bt, residual is not None, num_warps=4)
        ctx.save_for_backward(x, weight, bias)
        ctx.params = grid, bc, bt, eps, scale, residual is not None
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, bias = ctx.saved_tensors
        grid, bc, bt, eps, scale, add = ctx.params
        b, c, t = x.shape
        dx = torch.empty_like(x)
        partial = torch.empty((grid[0] * b, 2, c), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _norm_silu_backward[grid](x, weight, bias, grad.contiguous(), dx, partial, t,
                                      eps, scale, c, bc, bt, num_warps=4)
        dw, db = partial.sum(0).unbind()
        return dx, dw.to(weight.dtype), db.to(bias.dtype), grad if add else None, None, None


def try_channel_norm(x, norm, residual=None, scale=1.0):
    if not (x.ndim == 3 and x.is_contiguous() and 0 < x.size(1) <= 2048
            and eligible(x, "norm") and norm.channel_first):
        return None
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype
                                 or not residual.is_contiguous() or residual.device != x.device):
        return None
    for p in (norm.weight, norm.bias):
        if not p.is_contiguous() or p.device != x.device or p.shape != (x.size(1),):
            return None
    return _NormSiLU.apply(x, norm.weight, norm.bias, residual, norm.eps, float(scale))

