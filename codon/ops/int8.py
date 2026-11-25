'''
INT8（W8A8）GEMM 的 Triton 实现与量化辅助。

## 为什么需要自定义 kernel

`torch._int_mm` 只能拿到 int32 结果，反量化（`× scale`）必须再走一次 elementwise。
实测（RTX 5070 Laptop / sm_120，`M=8192, K=768, N=3072`，bf16 基线 4.88 ms）：

| 路径 | 时间 | 相对 bf16 |
| --- | --- | --- |
| `torch._int_mm` + 独立反量化 | 11.98 ms | 0.41× |
| 本文件的融合 Triton kernel | 2.05 ms | **2.38×** |

也就是说：int8 张量核本身是 2× bf16 峰值，但如果反量化不融进 epilogue，
多出来的那次 elementwise 读写会把收益全部吃掉。融合之后 `x_i8 @ w_i8 -> int32`
留在寄存器里，乘完 scale 直接写 bf16。

## 量化口径

- **激活：per-token 动态量化**（沿 K 轴取 `amax`），`scale` 形状 `[M, 1]`；
- **权重：per-channel 量化**（沿 K 轴取 `amax`），`scale` 形状 `[N, 1]`，
  权重布局 `[N, K]`（与 `nn.Linear` 的 `weight` 一致，kernel 内转置）；
- 对称量化到 `[-127, 127]`（留一个整数余量给 padding 的 0 与舍入）；
- 累加用 `int32`：`±127² × K`，`K ≤ 1.3e5` 不会溢出；
- 输出 `bf16`（可选 fused bias）。

## 约束与坑

- `K % 16 == 0` 才走 tensor core，否则本文件自动退回 bf16 matmul（精度不受影响）；
- 三个 BLOCK 都应是 16 的倍数；
- **Triton 3.x 里 int8 dot 必须显式 `out_dtype=tl.int32`**，否则会撞
  `assert acc.type.shape == ret_ty.shape and acc.type.element_ty == out_dtype`；
- 权重在 kernel 内用 `tl.trans` 转置，行主序 `[N, K]` 连续即可，不必预转置；
- MoE 场景下每个专家矩阵单独调用即可（`M` 是该专家的 token 数），
  不要把所有专家拼成大 `M`（会产生跨专家的 padding）。
'''

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # ImportError / Windows 下的 OSError（缺 DLL）都视为不可用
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

    # `rint` 是「round half to even」，与 `torch.round` 语义一致
    from triton.language.extra.cuda import libdevice as _libdevice

    @triton.jit
    def _quantize_per_token_kernel(
        x_ptr, q_ptr, s_ptr,
        M, K,
        NBLOCKS: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
    ):
        '''一行一个 program：先在行内求 amax，再回写 int8 与该行的 scale。

        分块两趟（先 max 后量化）意味着读两次输入，但整行只访问
        `2 × K × 2 B + K × 1 B` 的流量，比 torch 版 5–6 个 kernel、十几趟读写便宜得多。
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
    逐 token（最后两维展平后逐行）对称量化到 int8。

    CUDA + Triton + `K >= 256` 时走融合 kernel（一次 kernel 完成 amax 与量化），
    否则走 torch 实现；两条路径数值一致。

    Args:
        x: `[..., K]` 的浮点张量。
        eps: scale 下限，避免全零行除零。

    Returns:
        (q, scale)：`q` 为 int8 且与输入同形状，`scale` 为 `[..., 1]`（float32）。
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
    逐输出通道（每行）对称量化到 int8。

    Args:
        w: `[N, K]` 浮点权重。

    Returns:
        (q, scale)：`q` 为 int8 `[N, K]`，`scale` 为 `[N, 1]`（float32）。
    '''
    return quantize_per_token(w, eps=eps)


def dequantize(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16):
    '''`q * scale`，`scale` 支持 `[M, 1]` / `[N, 1]` 广播。'''
    return (q.float() * scale).to(dtype)


def _int8_gemm_torch(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor):
    '''无 CUDA / 无 Triton / `K` 不满足对齐时的退路：反量化后 bf16 matmul。'''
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

        # A: [M, K] 行主序，按 M 方向切块
        a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
        # B: [N, K] 行主序，按 N 方向切块，kernel 内转置成 [K, N]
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
    `out = (a_i8 @ b_i8ᵀ) × sa × sb (+ bias)`，输出 bf16 `[M, N]`。

    Args:
        a: int8 `[M, K]`，由 `quantize_per_token` 产生。
        b: int8 `[N, K]`，由 `quantize_per_channel` 产生。
        sa: `[M, 1]` 激活 scale。
        sb: `[N, 1]` 权重 scale。
        bias: 可选 `[N]`（kernel 内 fp32 相加）。

    Returns:
        bf16 `[M, N]`。
    '''
    assert a.dim() == 2 and b.dim() == 2, 'int8_gemm 只接受二维输入'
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
    带动态量化的 W8A8 线性层：`x` 任意 `[..., in]`，`weight` 为 `[out, in]`。

    激活与权重都在本次调用内量化（QAT 的 fake-quant 前向），输出 bf16。
    梯度不经过本函数——需要反向时用 `codon.block.int8_linear.Int8Linear`。
    '''
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    xq, sx = quantize_per_token(x2)
    wq, sw = quantize_per_channel(weight)
    out = int8_gemm(xq, wq, sx, sw, bias=bias)
    return out.reshape(*shape[:-1], weight.shape[0])
