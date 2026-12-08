'''
INT4 weights + INT8 activations (W4A8) GEMM and quantisation helpers.

## Why W4A8 rather than W4A4

- Weights are **static**, so per-channel symmetric int4 (`[-7, 7]`) cuts memory/bandwidth to
  half of int8 and a quarter of bf16, and training can absorb the error;
- Activations are **dynamic** (every batch can change `amax`); int4 has only 15 levels,
  so per-token plus per-group splitting still struggles to keep precision, whereas int8 activations
  already push quantisation error to ~1% at acceptable bandwidth cost.
- Int4 has no dedicated tensor-core mma either: this module **unpacks int4 to int8 inside the kernel
  and uses the int8 tensor core** (`tl.dot(int8, int8) -> int32`).
  The real win is "half the weight bandwidth + unpacking for free in registers"; FLOPs match int8.

## Quantisation scheme

- **Activations: per-token dynamic int8** (reuses `codon.qat.int8.quantize_per_token`);
- **Weights: symmetric int4** (`scale = amax / 7`), stored as `uint8 [N, K // 2]`,
  two nibbles pack adjacent K indices: `nibble = q + 8` (offset-binary, `0` is a free code point),
  low nibble holds even K, high nibble holds odd K;
- **Scale granularity**: per-channel (`[N, 1]`) by default; with `group_size=G` one scale per G
  elements along K (`[N, K // G]`). Smaller G means less error and more scale traffic; 32-128 are
  common choices (measured here, 64 was the precision/speed compromise; see the docs);
- Because it uses the int8 tensor core, **K must be 16-aligned** (int4 packing also requires an even K,
  and group-wise requires `K % G == 0` and `G % 16 == 0`);
- Output is bf16 (optional fused bias).

## Expected numerics

The relative weight error of W4A8 is `1 / 7 / 2 ~= 7%` (each weight rounds independently), an order of
magnitude above int8's `~0.4%`, so:

- During training (QAT) let the network adapt; sensitive layers such as the last layers / routers should stay bf16;
- At inference, use **group-wise** quantisation (`group_size=32/64/128`, one scale per G K
  elements) for lower error. Per-channel error comes from "the single largest weight in a row sets that row's step",
  group-wise spreads that amax over G elements; with random Gaussian weights (K=768, `mean|d|/mean|w|`)
  the relative weight error is 15.05% (per-channel) -> 12.57% (G=128) -> 11.45% (G=64) ->
  10.19% (G=32) -> 8.73% (G=16), and W4A8 output error 13.89% -> 11.75 / 10.78 / 9.73 / 8.56%.
  The cost is `K/G` times the scale traffic and float32 accumulation per K block in the GEMM; measured here at
  `M=4096,K=768,N=3072`:per-channel 0.30 ms,G=128 0.26,G=64 0.26,G=32 0.44
  (G~=128/64 is essentially free, slower from G=32; for `G < 32` `tl.dot` has too small a reduction dim and the torch fallback is used).

## Constraints and pitfalls

- `K % 2 == 0` to pack, `K % 16 == 0` for tensor cores, otherwise it falls back automatically
  to "unpack + bf16 matmul" (numerically equivalent, just slower);
- uint8 `>> 4` is a logical shift (zero fill), exactly what the offset-binary high nibble needs;
- `tl.interleave(lo, hi)` interleaves along the last dim, turning `[BLOCK_N, BLOCK_K//2]` back
  into `[BLOCK_N, BLOCK_K]` in K order (even indices first);
- Unpacked values are int8 `[-7, 7]` (not `[-8, 7]`), leaving plenty of int32 headroom for `7^2 * K`.
'''

import torch

from .int8 import HAS_TRITON, dequantize, int8_gemm, quantize_per_token

if HAS_TRITON:
    import triton
    import triton.language as tl

__all__ = [
    'INT4_MAX',
    'pack_int4',
    'unpack_int4',
    'quantize_weight_int4',
    'dequantize_int4',
    'int4_gemm',
    'w4a8_linear',
]

# Symmetric int4 positive max; the negative side uses -7 (not -8) to stay strictly symmetric with unbiased error.
INT4_MAX = 7

_MIN_K_ALIGN = 16
_EPS = 1e-5
# Suggested default for group-wise scales (`Int4Linear` still defaults to per-channel).
DEFAULT_GROUP_SIZE = 64
# For small tensors (e.g. a single weight layer < 64K elements) the torch version is cheaper: the fused kernel's fixed
# launch cost is about the same as 5 elementwise ops, so an extra compile is not worth it.
_UNPACK_MIN_NUMEL = 1 << 16


if HAS_TRITON:

    @triton.jit
    def _unpack_int4_kernel(packed_ptr, out_ptr, N, BLOCK: tl.constexpr):
        '''
        Unpack in a single kernel: read uint8, write int8 (`[-8, 7]`).

        Store via `tl.join` packing (lo, hi) into contiguous `[BLOCK, 2]` -
        **never** write `2*offs` / `2*offs+1` separately: that is an uncoalesced store, measured 10x slower.
        '''
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        packed = tl.load(packed_ptr + offs, mask=mask, other=0)
        lo = (packed & 0x0F).to(tl.int8) - 8
        hi = ((packed >> 4) & 0x0F).to(tl.int8) - 8
        vals = tl.join(lo, hi)
        cols = tl.arange(0, 2)
        tl.store(out_ptr + offs[:, None] * 2 + cols[None, :], vals,
                 mask=mask[:, None])


def _unpack_int4_triton(packed: torch.Tensor, dtype: torch.dtype = torch.int8) -> torch.Tensor:
    n = packed.numel()
    out = torch.empty((n, 2), dtype=torch.int8, device=packed.device)
    block = 2048
    _unpack_int4_kernel[(triton.cdiv(n, block),)](
        packed.reshape(-1), out, n, BLOCK=block,
    )
    shape = packed.shape[:-1] + (2 * packed.shape[-1],)
    out = out.reshape(shape)
    return out if dtype == torch.int8 else out.to(dtype)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    '''
    Pack an int8 tensor valued in `[-8, 7]` into uint8 two at a time along the last dim.

    Layout: `packed[..., i] = (q[..., 2i] + 8) | ((q[..., 2i+1] + 8) << 4)`.

    Args:
        q: int8 tensor whose last dim must be even.

    Returns:
        uint8 tensor whose last dim is `q.shape[-1] // 2`.
    '''
    if q.dtype != torch.int8:
        q = q.to(torch.int8)
    K = q.shape[-1]
    if K % 2 != 0:
        raise ValueError(f'pack_int4 requires an even last dim, got {K}')
    u = (q.to(torch.int16) + 8).clamp_(0, 15).to(torch.uint8)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_int4(packed: torch.Tensor, dtype: torch.dtype = torch.int8) -> torch.Tensor:
    '''
    Inverse of `pack_int4`.

    Args:
        packed: uint8 tensor whose last dim is the packed byte count.
        dtype: output type; `torch.int8` yields integers in `[-8, 7]`, float types yield the pre-dequant integers.

    Returns:
        Shape `packed.shape[:-1] + (2 * packed.shape[-1],)`.
    '''
    if packed.dtype != torch.uint8:
        packed = packed.to(torch.uint8)
    K = 2 * packed.shape[-1]
    if packed.is_cuda and HAS_TRITON and packed.numel() >= _UNPACK_MIN_NUMEL:
        return _unpack_int4_triton(packed, dtype)
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], K)
    return out.to(dtype)


def quantize_weight_int4(w: torch.Tensor, eps: float = _EPS,
                         group_size: int = None):
    '''
    Symmetrically quantise to int4 and pack.

    Args:
        w: `[N, K]` float weight (any dtype; computed in fp32 internally).
        eps: scale floor, avoiding division by zero on all-zero rows.
        group_size: `None` = per-channel (one scale per output channel, `[N, 1]`);
            with `G`, one scale per G elements along K (`[N, K // G]`); requires
            `K % G == 0` and `G % 2 == 0` (packing pairs adjacent K).

    Returns:
        (packed, scale): `packed` is uint8 `[N, K // 2]`; `scale` is float32
        `[N, 1]` (per-channel) or `[N, K // G]` (group-wise).
    '''
    if w.dim() != 2:
        raise ValueError(f'quantize_weight_int4 only accepts 2-D weights, got {tuple(w.shape)}')
    K = w.shape[1]
    if K % 2 != 0:
        raise ValueError(f'INT4 packing requires an even in_features, got {K}')
    wf = w.float()
    if group_size is None:
        amax = wf.abs().amax(dim=-1, keepdim=True)
        scale = (amax / float(INT4_MAX)).clamp_min(eps)
        q = torch.round(wf / scale).clamp_(-float(INT4_MAX), float(INT4_MAX)).to(torch.int8)
        return pack_int4(q), scale

    group_size = int(group_size)
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f'group_size must be a positive even number, got {group_size}')
    if K % group_size != 0:
        raise ValueError(f'group-wise quantisation requires K % group_size == 0, '
                         f'got K={K}, group_size={group_size}')
    wg = wf.reshape(wf.shape[0], K // group_size, group_size)
    amax = wg.abs().amax(dim=-1)                              # [N, K // G]
    scale = (amax / float(INT4_MAX)).clamp_min(eps)
    q = torch.round(wg / scale.unsqueeze(-1)).clamp_(
        -float(INT4_MAX), float(INT4_MAX)).to(torch.int8)
    return pack_int4(q.reshape(w.shape[0], K)), scale


def _apply_int4_scale(w: torch.Tensor, scale: torch.Tensor,
                      dtype: torch.dtype = torch.bfloat16,
                      group_size: int = None) -> torch.Tensor:
    '''Dequantise (already unpacked) int4 integer values with per-channel / group-wise scales.'''
    scale = scale.float()
    if scale.dim() == 2 and scale.shape[1] > 1:
        K = w.shape[1]
        G = int(group_size) if group_size else K // scale.shape[1]
        w = (w.reshape(w.shape[0], -1, G) * scale.unsqueeze(-1)).reshape(w.shape[0], K)
    else:
        w = w * scale
    return w.to(dtype)


def dequantize_int4(packed: torch.Tensor, scale: torch.Tensor,
                    dtype: torch.dtype = torch.bfloat16,
                    group_size: int = None) -> torch.Tensor:
    '''
    `unpack_int4(packed) * scale`.

    With `scale` shaped `[N, 1]` it broadcasts per row (per-channel); with `[N, K // G]` it groups along K
    (group-wise; `group_size` may be omitted and is inferred from the shape).
    '''
    w = unpack_int4(packed, dtype=torch.float32)
    return _apply_int4_scale(w, scale, dtype, group_size)


def _int4_gemm_torch(a: torch.Tensor, b_packed: torch.Tensor,
                     sa: torch.Tensor, sb: torch.Tensor,
                     group_size: int = None):
    '''Fallback: unpack to int8, then dequantise into a bf16 matmul (mathematically equal to the kernel).'''
    b = unpack_int4(b_packed, dtype=torch.int8)
    x = dequantize(a, sa)
    if group_size is None and sb.dim() == 2 and sb.shape[1] > 1:
        group_size = a.shape[1] // sb.shape[1]
    w = _apply_int4_scale(b.float(), sb, x.dtype, group_size)
    return x @ w.transpose(-1, -2)


if HAS_TRITON:

    @triton.jit
    def _int4_gemm_kernel(
        a_ptr, b_ptr, c_ptr, bias_ptr, sa_ptr, sb_ptr,
        M, N, K,
        stride_cm, stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        '''Same as `_int8_gemm_kernel` except B is packed uint8, unpacked to int8 inside each block.'''
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        rk2 = tl.arange(0, BLOCK_K // 2)

        a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
        # B: [N, K//2] uint8, row-major
        b_ptrs = b_ptr + rn[:, None] * (K // 2) + rk2[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0)
            packed = tl.load(b_ptrs, mask=(rn[:, None] < N) & (rk2[None, :] < K // 2), other=8)
            lo = (packed & 0x0F).to(tl.int8) - 8
            hi = ((packed >> 4) & 0x0F).to(tl.int8) - 8
            b = tl.interleave(lo, hi)                       # [BLOCK_N, BLOCK_K] int8
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K // 2
            rk += BLOCK_K

        sa = tl.load(sa_ptr + rm, mask=rm < M, other=0.0)
        sb = tl.load(sb_ptr + rn, mask=rn < N, other=0.0)
        out = acc.to(tl.float32) * sa[:, None] * sb[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + rn, mask=rn < N, other=0.0)
            out += bias[None, :]

        c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
        tl.store(c_ptrs, out.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _int8_group_scale_kernel(
        a_ptr, b_ptr, c_ptr, bias_ptr, sa_ptr, sb_ptr,
        M, N, K,
        stride_cm, stride_cn,
        HAS_BIAS: tl.constexpr,
        GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        '''
        Group-wise "unpack then compute" version: `b` is already int8 `[N, K]`, `sb` is
        `[N, K // GROUP]`.

        Twice as fast as unpacking inside the K loop (the in-tile `tl.interleave` layout conversion is expensive),
        at the cost of one extra unpack kernel read/write (~30 us at `K=768, N=3072`).
        '''
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, GROUP)

        a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
        b_ptrs = b_ptr + rn[:, None] * K + rk[None, :]
        sb_ptrs = sb_ptr + rn * (K // GROUP)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g in range(0, K // GROUP):
            a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0)
            b = tl.load(b_ptrs, mask=(rn[:, None] < N) & (rk[None, :] < K), other=0)
            partial = tl.dot(a, tl.trans(b), out_dtype=tl.int32).to(tl.float32)
            sb = tl.load(sb_ptrs + g, mask=rn < N, other=0.0)
            acc += partial * sb[None, :]
            a_ptrs += GROUP
            b_ptrs += GROUP

        sa = tl.load(sa_ptr + rm, mask=rm < M, other=0.0)
        out = acc * sa[:, None]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + rn, mask=rn < N, other=0.0)
            out += bias[None, :]

        c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
        tl.store(c_ptrs, out.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def _triton_launch(a, b_packed, sa, sb, bias=None, block_m=64, block_n=64, block_k=64):
    M, K = a.shape
    N = b_packed.shape[0]
    out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _int4_gemm_kernel[grid](
        a, b_packed, out, bias if bias is not None else a, sa, sb,
        M, N, K,
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return out


def _triton_launch_grouped_int8(a, b_i8, sa, sb, group_size, bias=None,
                                block_m=64, block_n=64):
    '''Group-wise GEMM in "unpack first, then compute" form: `b_i8` is int8 `[N, K]`.'''
    M, K = a.shape
    N = b_i8.shape[0]
    group = int(group_size)
    out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _int8_group_scale_kernel[grid](
        a, b_i8, out, bias if bias is not None else a, sa, sb,
        M, N, K,
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None,
        GROUP=group,
        BLOCK_M=block_m, BLOCK_N=block_n,
    )
    return out


def int4_gemm(
    a: torch.Tensor,
    b_packed: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    bias: torch.Tensor = None,
    fused: bool = False,
    group_size: int = None,
):
    '''
    `out = (a_i8 @ unpack(b_u4).T) * sa * sb (+ bias)`, output bf16 `[M, N]`.

    Three CUDA fast paths (mathematically equivalent):

    - **per-channel** (`sb` shaped `[N, 1]`), `fused=False` (default): first unpack the weights to int8 with
      one `_unpack_int4_kernel` pass, then go through `codon.qat.int8.int8_gemm`.
      Measured faster than the fused version here: the int8 dot operands need no in-kernel reshuffle, and
      the 2.4 MB unpack write-back is far cheaper than `tl.interleave` inside a tile;
    - **per-channel**, `fused=True`: `_int4_gemm_kernel` unpacks on the fly inside the GEMM K loop,
      saving one weight read/write but adding register/SMEM layout conversions (slower here; kept for comparison);
    - **group-wise** (`sb` shaped `[N, K // G]`): unpack once with `unpack_int4`, then run
      `_int8_group_scale_kernel` (the K loop walks G-sized blocks, multiplying each group's scale into the float32 sum).
      About twice as fast as the in-tile unpack version (`M=4096,K=768,N=3072`: 0.52 -> 0.26 ms);
      for `G < 32` `tl.dot`'s reduction dim is too small, falling back to torch unpack + bf16 matmul (slow but correct).
      `group_size` may be omitted and is inferred from `sb`'s shape.

    Args:
        a: int8 `[M, K]` produced by `quantize_per_token`.
        b_packed: uint8 `[N, K // 2]` produced by `quantize_weight_int4`.
        sa: `[M, 1]` activation scale.
        sb: `[N, 1]` weight scale (per-channel) or `[N, K // G]` (group-wise).
        bias: optional `[N]` (added in fp32 inside the kernel).
        fused: use the "unpack inside GEMM" kernel (affects per-channel only).
        group_size: group-wise group size; inferred from `sb` when omitted.

    Returns:
        bf16 `[M, N]`.
    '''
    assert a.dim() == 2 and b_packed.dim() == 2, 'int4_gemm only accepts 2-D inputs'
    K = a.shape[1]
    grouped = sb.dim() == 2 and sb.shape[1] > 1
    fast = (
        HAS_TRITON
        and a.is_cuda
        and K % _MIN_K_ALIGN == 0
        and a.dtype == torch.int8
        and b_packed.dtype == torch.uint8
    )
    if grouped:
        group_size = int(group_size) if group_size else K // sb.shape[1]
        # the int8 tensor core needs a reduction dim >= 32: GROUP=16 must use the torch fallback (slow but correct).
        if fast and group_size >= 32:
            # unpack the weights to int8 first (join kernel, ~30 us at `K=768, N=3072`), then run
            # "int8 dot + per-group scale". About twice as fast as unpacking inside the K loop: the in-tile
            # `tl.interleave` layout conversion is expensive, one unpack read/write is cheap.
            b_i8 = unpack_int4(b_packed, torch.int8).contiguous()
            return _triton_launch_grouped_int8(a.contiguous(), b_i8,
                                               sa.reshape(-1), sb.float().contiguous(),
                                               group_size, bias=bias)
        out = _int4_gemm_torch(a, b_packed, sa, sb, group_size=group_size)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out
    if fast and fused:
        return _triton_launch(a.contiguous(), b_packed.contiguous(),
                              sa.reshape(-1), sb.reshape(-1), bias=bias)
    if fast:
        return int8_gemm(a, unpack_int4(b_packed), sa, sb, bias=bias)
    out = _int4_gemm_torch(a, b_packed, sa, sb, group_size=group_size)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out


def w4a8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
    group_size: int = None,
):
    '''
    W4A8 linear layer with dynamic quantisation (fake-quant forward): `x` any `[..., in]`, `weight` `[out, in]`.

    Activations quantise to int8 and weights to packed int4 inside this call; output is bf16.
    Gradients do not flow through this function - use `codon.qat.Int4Linear` when you need backward.
    '''
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    xq, sx = quantize_per_token(x2)
    wp, sw = quantize_weight_int4(weight, group_size=group_size)
    out = int4_gemm(xq, wp, sx, sw, bias=bias, group_size=group_size)
    return out.reshape(*shape[:-1], weight.shape[0])
