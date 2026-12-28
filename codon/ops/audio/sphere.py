"""Per-frame spherical projection, optional bounded tangent rotation and VJP."""
import torch
from ._dispatch import eligible, triton, tl


if triton is not None:
    @triton.jit
    def _sphere(Z, Direction, Angle, DY, Out, C: tl.constexpr, BC: tl.constexpr,
                NOISE: tl.constexpr, BWD: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, BC)
        idx = row * C + col
        valid = col < C
        x = tl.load(Z + idx, valid, 0.).to(tl.float32)
        norm = tl.sqrt(tl.sum(x * x, 0))
        inv = 1.0 / tl.maximum(norm, 1.e-12)
        unit = x * inv
        if NOISE:
            d = tl.load(Direction + idx, valid, 0.).to(tl.float32)
            angle = tl.load(Angle + row).to(tl.float32)
            dot = tl.sum(d * unit, 0)
            p = d - dot * unit
            length = tl.sqrt(tl.sum(p * p, 0))
            ip = 1.0 / tl.maximum(length, 1.e-12)
            tangent = p * ip
        if BWD:
            g = tl.load(DY + idx, valid, 0.).to(tl.float32) * tl.sqrt(C * 1.)
            if NOISE:
                gt = g * tl.sin(angle)
                gp = (gt - tl.where(length >= 1.e-12, tl.sum(gt * tangent, 0), 0.) * tangent) * ip
                g = g * tl.cos(angle) - dot * gp - d * tl.sum(gp * unit, 0)
            result = (g - tl.where(norm >= 1.e-12, tl.sum(g * unit, 0), 0.) * unit) * inv
        else:
            result = unit
            if NOISE:
                result = unit * tl.cos(angle) + tangent * tl.sin(angle)
            result = result * tl.sqrt(C * 1.)
        tl.store(Out + idx, result, valid)


def _launch(z, direction, angle, grad):
    c = z.shape[-1]
    out = torch.empty_like(z)
    with torch.cuda.device(z.device):
        _sphere[(z.numel() // c,)](z, direction, angle, grad, out, c, triton.next_power_of_2(c),
                                    direction is not None, grad is not None, num_warps=1)
    return out


class _Sphere(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, direction, angle):
        ctx.save_for_backward(z, direction, angle)
        return _launch(z, direction, angle, None)

    @staticmethod
    def backward(ctx, grad):
        return _launch(*ctx.saved_tensors, grad.contiguous()), None, None


def project_sphere(z, noise=0.0):
    direction = angle = None
    if noise:
        direction = torch.randn_like(z, dtype=torch.float32)
        angle = torch.rand_like(z[:, :1], dtype=torch.float32) * noise
    if z.ndim == 3 and 32 <= z.shape[1] <= 1024 and eligible(z, "sphere"):
        # The encoder's projection is a transposed [B,T,C] linear output.
        if noise:
            direction = direction.transpose(1, 2).contiguous()
            angle = angle.contiguous()
        return _Sphere.apply(z.transpose(1, 2).contiguous(), direction, angle).transpose(1, 2)
    unit = torch.nn.functional.normalize(z.float(), dim=1)
    if noise:
        tangent = direction - (direction * unit).sum(1, keepdim=True) * unit
        unit = unit * angle.cos() + torch.nn.functional.normalize(tangent, dim=1) * angle.sin()
    return (unit * z.shape[1] ** 0.5).to(z.dtype)

