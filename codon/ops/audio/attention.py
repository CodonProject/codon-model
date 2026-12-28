"""Short-query right-aligned causal attention for the audio KV cache."""
import torch
from ._dispatch import eligible, triton, tl


if triton is not None:
    @triton.jit(do_not_specialize=["N", "SKB", "SK", "SVB", "SV"])
    def _short_attention(Q, K, V, Y, N, SQB, SQH, SQT, SKB, SK, SKT, SVB, SV, SVT,
                         H: tl.constexpr, T: tl.constexpr, WINDOW: tl.constexpr):
        row = tl.program_id(0)
        b = row // (H*T)
        h = row // T % H
        t = row % T
        end = N - T + t
        j = end - tl.arange(0, 64)
        d = tl.arange(0, 64)
        valid = (j >= 0) & (j > end - WINDOW)
        q = tl.load(Q + b*SQB + h*SQH + t*SQT + d).to(tl.float32)
        k = tl.load(K + b*SKB + h*SK + j[:, None]*SKT + d[None, :], valid[:, None], 0.)
        logits = tl.where(valid, tl.sum(k.to(tl.float32) * q[None, :], 1) * 0.125, -float("inf"))
        p = tl.exp(logits - tl.max(logits, 0))
        v = tl.load(V + b*SVB + h*SV + j[:, None]*SVT + d[None, :], valid[:, None], 0.)
        result = tl.sum(p[:, None] * v.to(tl.float32), 0) / tl.sum(p, 0)
        tl.store(Y + row * 64 + d, result)


def try_short_attention(q, k, v, window):
    if (torch.is_grad_enabled() or not eligible(q, "attention") or window is None
            or not 0 <= window < 64 or q.ndim != 4 or k.ndim != 4 or k.shape != v.shape
            or q.shape[:2] != k.shape[:2] or q.size(-1) != 64 or k.size(-1) != 64
            or not 1 <= q.size(2) <= min(k.size(2), 4)
            or any(a.stride(-1) != 1 or a.device != q.device or a.dtype != q.dtype for a in (q, k, v))):
        return None
    b, h, t, _ = q.shape
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    with torch.cuda.device(q.device):
        _short_attention[(b*h*t,)](q, k, v, out, k.size(2), *q.stride()[:3], *k.stride()[:3],
                                    *v.stride()[:3], h, t, window + 1, num_warps=4)
    return out

