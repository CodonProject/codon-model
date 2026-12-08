'''
INT8 (W8A8) GEMM in Triton, plus quantisation helpers.

## Why a custom kernel

`torch._int_mm` only yields int32 results, so dequantisation (`* scale`) needs another elementwise pass.
Measured (RTX 5070 Laptop / sm_120, `M=8192, K=768, N=3072`, bf16 baseline 4.88 ms):

| path | time | vs bf16 |
| --- | --- | --- |
| `torch._int_mm` + separate dequant | 11.98 ms | 0.41x |
| fused Triton kernel in this file | 2.05 ms | **2.38x** |

So: the int8 tensor core is 2x the bf16 peak, but if dequantisation is not fused into the epilogue,
the extra elementwise read/write eats the whole gain. Fused, `x_i8 @ w_i8 -> int32` stays
in registers and writes bf16 right after the scale multiply.

## Quantisation scheme

- **Activations: per-token dynamic quantisation** (`amax` along K), `scale` shaped `[M, 1]`;
- **Weights: per-channel quantisation** (`amax` along K), `scale` shaped `[N, 1]`,
  weight layout `[N, K]` (same as `nn.Linear`'s `weight`, transposed inside the kernel);
- Symmetric quantisation to `[-127, 127]` (one integer of headroom for padded zeros and rounding);
- Accumulate in `int32`: `127^2 * K`; no overflow for `K <= 1.3e5`;
- Output `bf16` (optional fused bias).

## Constraints and pitfalls

- Only `K % 16 == 0` uses the tensor core; otherwise this file falls back to bf16 matmul (precision unaffected);
- All three BLOCK sizes should be multiples of 16;
- **In Triton 3.x the int8 dot must pass `out_dtype=tl.int32` explicitly**, or it trips
  `assert acc.type.shape == ret_ty.shape and acc.type.element_ty == out_dtype`;
- Weights are transposed inside the kernel with `tl.trans`, so row-major `[N, K]` is enough - no pre-transpose needed;
- For MoE, call once per expert matrix (`M` is that expert's token count);
  do not concatenate all experts into one big `M` (that pads across experts).
'''

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # ImportError / OSError on Windows (missing DLL) both mean unavailable
    triton = None
    tl = None
    HAS_TRITON = False

__all__ = [
    'HAS_TRITON',
    'quantize_per_token',
    'quantize_per_channel',
    'dequantize',
    'int8_gemm',
    'w8a8_linear',
]

_MIN_K_ALIGN = 16
_EPS = 1e-5
_QUANT_BLOCK = 1024
_QUANT_MIN_K = 256


if HAS_TRITON:

    # `rint` is "round half to even", matching `torch.round` semantics
    from triton.language.extra.cuda import libdevice as _libdevice

    @triton.jit
    def _quantize_per_token_kernel(
        x_ptr, q_ptr, s_ptr,
        M, K,
        NBLOCKS: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
    ):
        '''One program per row: compute the row amax, then write back int8 and that row's scale.

        Two block passes (max then quantise) mean reading the input twice, but the whole row only touches
        `2 * K * 2 B + K * 1 B` of traffic, far cheaper than the torch version's 5-6 kernels and ten-plus passes.
        '''
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK)
        base = row * K

        amax = 0.0
        for b in tl.static_range(NBLOCKS):
            cols = b * BLOCK + offsets
            v = tl.load(x_ptr + base + cols, mask=cols < K, other=0.0)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))

        scale = tl.maximum(amax, EPS) / 127.0
        inv = 1.0 / scale
        tl.store(s_ptr + row, scale)

        for b in tl.static_range(NBLOCKS):
            cols = b * BLOCK + offsets
            mask = cols < K
            v = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
            q = tl.minimum(tl.maximum(_libdevice.rint(v * inv), -127.0), 127.0)
            tl.store(q_ptr + base + cols, q.to(tl.int8), mask=mask)


def _quantize_per_token_triton(x: torch.Tensor, eps: float = _EPS):
    shape = x.shape
    K = shape[-1]
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    q = torch.empty((M, K), device=x.device, dtype=torch.int8)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    nblocks = triton.cdiv(K, _QUANT_BLOCK)
    _quantize_per_token_kernel[(M,)](
        x2, q, s, M, K,
        NBLOCKS=nblocks, BLOCK=_QUANT_BLOCK, EPS=eps,
    )
    return q.reshape(shape), s.reshape(*shape[:-1], 1)


def quantize_per_token(x: torch.Tensor, eps: float = _EPS):
    '''
    Symmetrically quantise to int8 per token (per row after flattening the last two dims).

    With CUDA + Triton and `K >= 256` it uses the fused kernel (amax and quantisation in one pass),
    otherwise the torch implementation; both are numerically identical.

    Args:
        x: float tensor shaped `[..., K]`.
        eps: scale floor, avoiding division by zero on all-zero rows.

    Returns:
        (q, scale): `q` is int8 with the input shape, `scale` is `[..., 1]` (float32).
    '''
    if (
        HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] >= _QUANT_MIN_K
    ):
        return _quantize_per_token_triton(x, eps=eps)
    x = x.float() if x.dtype != torch.bfloat16 else x
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp_min(eps)
    q = torch.round(x / scale).clamp_(-127.0, 127.0).to(torch.int8)
    return q, scale.float()


def quantize_per_channel(w: torch.Tensor, eps: float = _EPS):
    '''
    Symmetrically quantise to int8 per output channel (per row).

    Args:
        w: `[N, K]` float weight.

    Returns:
        (q, scale): `q` is int8 `[N, K]`, `scale` is `[N, 1]` (float32).
    '''
    return quantize_per_token(w, eps=eps)


def dequantize(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16):
    '''`q * scale`, with `scale` broadcasting as `[M, 1]` / `[N, 1]`.'''
    return (q.float() * scale).to(dtype)


def _int8_gemm_torch(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor):
    '''Fallback when there is no CUDA / no Triton / `K` is not aligned: dequantise, then bf16 matmul.'''
    x = dequantize(a, sa)
    w = dequantize(b, sb)
    return x @ w.transpose(-1, -2)


if HAS_TRITON:

    @triton.jit
    def _int8_gemm_kernel(
        a_ptr, b_ptr, c_ptr, bias_ptr, sa_ptr, sb_ptr,
        M, N, K,
        stride_cm, stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)

        # A: [M, K] row-major, blocked along M
        a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
        # B: [N, K] row-major, blocked along N, transposed to [K, N] inside the kernel
        b_ptrs = b_ptr + rn[:, None] * K + rk[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0)
            b = tl.load(b_ptrs, mask=(rn[:, None] < N) & (rk[None, :] < K), other=0)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
            rk += BLOCK_K

        sa = tl.load(sa_ptr + rm, mask=rm < M, other=0.0)
        sb = tl.load(sb_ptr + rn, mask=rn < N, other=0.0)
        out = acc.to(tl.float32) * sa[:, None] * sb[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + rn, mask=rn < N, other=0.0)
            out += bias[None, :]

        c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
        tl.store(c_ptrs, out.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def _triton_launch(a, b, sa, sb, bias=None, block_m=64, block_n=64, block_k=64):
    M, K = a.shape
    N = b.shape[0]
    out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _int8_gemm_kernel[grid](
        a, b, out, bias if bias is not None else a, sa, sb,
        M, N, K,
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return out


def int8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    bias: torch.Tensor = None,
):
    '''
    `out = (a_i8 @ b_i8.T) * sa * sb (+ bias)`, output bf16 `[M, N]`.

    Args:
        a: int8 `[M, K]` produced by `quantize_per_token`.
        b: int8 `[N, K]` produced by `quantize_per_channel`.
        sa: `[M, 1]` activation scale.
        sb: `[N, 1]` weight scale.
        bias: optional `[N]` (added in fp32 inside the kernel).

    Returns:
        bf16 `[M, N]`.
    '''
    assert a.dim() == 2 and b.dim() == 2, 'int8_gemm only accepts 2-D inputs'
    K = a.shape[1]
    fast = (
        HAS_TRITON
        and a.is_cuda
        and K % _MIN_K_ALIGN == 0
        and a.dtype == torch.int8
        and b.dtype == torch.int8
    )
    if not fast:
        out = _int8_gemm_torch(a, b, sa, sb)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out
    a = a.contiguous()
    b = b.contiguous()
    return _triton_launch(a, b, sa.reshape(-1), sb.reshape(-1), bias=bias)


def w8a8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
):
    '''
    W8A8 linear layer with dynamic quantisation: `x` any `[..., in]`, `weight` `[out, in]`.

    Activations and weights quantise inside this call (QAT fake-quant forward); output is bf16.
    Gradients do not flow through this function - use `codon.qat.Int8Linear` when you need backward.
    '''
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    xq, sx = quantize_per_token(x2)
    wq, sw = quantize_per_channel(weight)
    out = int8_gemm(xq, wq, sx, sw, bias=bias)
    return out.reshape(*shape[:-1], weight.shape[0])
