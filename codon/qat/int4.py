'''
INT4 权重 + INT8 激活（W4A8）的 GEMM 实现与量化辅助。

## 为什么是 W4A8 而不是 W4A4

- 权重是**静态**的，可以用 per-channel 的对称 int4（`[-7, 7]`）把显存/带宽压到
  int8 的一半、bf16 的四分之一，误差还能靠训练吸收；
- 激活是**动态**的（每个 batch 的 `amax` 都可能变），int4 只有 15 个电平，
  per-token 再切成 per-group 也难保住精度；而 int8 激活已经能把量化误差压到
  ~1%，付出的带宽可以接受。
- 硬件上 int4 也没有独立的 tensor core mma：本模块的做法是**在 kernel 内把
  int4 解包成 int8，再走 int8 tensor core**（`tl.dot(int8, int8) -> int32`）。
  所以真正的收益是「权重带宽减半 + 解包在寄存器里免费完成」，FLOPs 与 int8 相同。

## 量化口径

- **激活：per-token 动态 int8**（复用 `codon.qat.int8.quantize_per_token`）；
- **权重：对称 int4**（`scale = amax / 7`），存储为 `uint8 [N, K // 2]`，
  两个 nibble 打包相邻两个 K 下标：`nibble = q + 8`（offset-binary，`0` 是空闲码点），
  低 nibble 管偶数 K、高 nibble 管奇数 K；
- **scale 的粒度**：默认 per-channel（`[N, 1]`）；给 `group_size=G` 时沿 K 每 G 个
  元素一个 scale（`[N, K // G]`）。`G` 越小误差越小、scale 流量越大，32–128 是常见档位
  （本机实测 64 是精度/速度的折中，见文档）；
- 因为用 int8 tensor core，**K 必须 16 对齐**（int4 打包还额外要求 K 是偶数，
  group-wise 还要求 `K % G == 0` 且 `G % 16 == 0`）；
- 输出 bf16（可选 fused bias）。

## 数值预期

W4A8 的权重相对误差量级是 `1 / 7 / 2 ≈ 7%`（每个权重独立舍入），比 int8 的
`~0.4%` 大一个数量级以上，所以：

- 训练时（QAT）让网络适应这种误差，最后几层/路由器这类敏感层应保持 bf16；
- 推理时若要更小的误差，用 **group-wise** 量化（`group_size=32/64/128`，每 G 个 K
  一个 scale）。per-channel 的误差来自「一行里最大的那个权重决定整行步长」，
  group-wise 把这个 amax 摊到 G 个元素上，随机高斯权重下实测（K=768，`mean|Δ|/mean|w|`）
  权重相对误差 15.05%（per-channel）→ 12.57%（G=128）→ 11.45%（G=64）→
  10.19%（G=32）→ 8.73%（G=16），W4A8 输出误差 13.89% → 11.75 / 10.78 / 9.73 / 8.56%。
  代价是 scale 流量变为 `K/G` 倍、GEMM 里按 K 块做 float32 累加，本机实测
  `M=4096,K=768,N=3072`：per-channel 0.30 ms、G=128 0.26、G=64 0.26、G=32 0.44
  （G≈128/64 基本免费，G=32 起变慢；`G < 32` 时 `tl.dot` 收缩维不够，只能走 torch 退路）。

## 约束与坑

- `K % 2 == 0` 才能打包，`K % 16 == 0` 才走 tensor core，否则自动退回
  「解包 + bf16 matmul」（数值等价，只是慢）；
- uint8 的 `>> 4` 是逻辑右移（高位补 0），正好对应 offset-binary 的高 nibble；
- `tl.interleave(lo, hi)` 在最后一维交替拼接，正好把 `[BLOCK_N, BLOCK_K//2]`
  还原成 `[BLOCK_N, BLOCK_K]` 的 K 顺序（偶数位在前）；
- 解包后是 int8 的 `[-7, 7]`（不是 `[-8, 7]`），`±7² × K` 的 int32 累加余量很大。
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

# 对称 int4 的正向最大值；负向取 -7（不用 -8，保持严格对称，误差不偏置）。
INT4_MAX = 7

_MIN_K_ALIGN = 16
_EPS = 1e-5
# group-wise scale 的默认建议值（`Int4Linear` 的默认仍是 per-channel）。
DEFAULT_GROUP_SIZE = 64
# 小张量（如单层权重 < 64K 元素）用 torch 版更划算：融合 kernel 的 launch 固定开销
# 和 5 个 elementwise 差不多，不值得多一次编译。
_UNPACK_MIN_NUMEL = 1 << 16


if HAS_TRITON:

    @triton.jit
    def _unpack_int4_kernel(packed_ptr, out_ptr, N, BLOCK: tl.constexpr):
        '''
        一次 kernel 完成解包：读 uint8，写 int8（`[-8, 7]`）。

        写出时用 `tl.join` 把 (lo, hi) 拼成连续的 `[BLOCK, 2]` 再 store ——
        **不要**分别写 `2*offs` / `2*offs+1`，那是非合并写，实测慢 10 倍。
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
    把取值在 `[-8, 7]` 的 int8 张量沿最后一维两两打包成 uint8。

    布局：`packed[..., i] = (q[..., 2i] + 8) | ((q[..., 2i+1] + 8) << 4)`。

    Args:
        q: int8 张量，最后一维必须是偶数。

    Returns:
        uint8 张量，最后一维是 `q.shape[-1] // 2`。
    '''
    if q.dtype != torch.int8:
        q = q.to(torch.int8)
    K = q.shape[-1]
    if K % 2 != 0:
        raise ValueError(f'pack_int4 需要最后一维为偶数，得到 {K}')
    u = (q.to(torch.int16) + 8).clamp_(0, 15).to(torch.uint8)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_int4(packed: torch.Tensor, dtype: torch.dtype = torch.int8) -> torch.Tensor:
    '''
    `pack_int4` 的逆运算。

    Args:
        packed: uint8 张量，最后一维是打包后的字节数。
        dtype: 输出类型；`torch.int8` 给出 `[-8, 7]` 的整数值，浮点类型则给出反量化前的整数值。

    Returns:
        形状 `packed.shape[:-1] + (2 * packed.shape[-1],)`。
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
    对称量化到 int4 并打包。

    Args:
        w: `[N, K]` 浮点权重（任意 dtype，内部用 fp32 计算）。
        eps: scale 下限，避免全零行除零。
        group_size: `None` 为 per-channel（每个输出通道一个 scale，`[N, 1]`）；
            给 `G` 时沿 K 轴每 G 个元素一个 scale（`[N, K // G]`），要求
            `K % G == 0`、`G % 2 == 0`（打包按相邻两个 K 拼字节）。

    Returns:
        (packed, scale)：`packed` 为 uint8 `[N, K // 2]`；`scale` 为 float32
        `[N, 1]`（per-channel）或 `[N, K // G]`（group-wise）。
    '''
    if w.dim() != 2:
        raise ValueError(f'quantize_weight_int4 只接受二维权重，得到 {tuple(w.shape)}')
    K = w.shape[1]
    if K % 2 != 0:
        raise ValueError(f'INT4 打包要求 in_features 为偶数，得到 {K}')
    wf = w.float()
    if group_size is None:
        amax = wf.abs().amax(dim=-1, keepdim=True)
        scale = (amax / float(INT4_MAX)).clamp_min(eps)
        q = torch.round(wf / scale).clamp_(-float(INT4_MAX), float(INT4_MAX)).to(torch.int8)
        return pack_int4(q), scale

    group_size = int(group_size)
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f'group_size 必须是正偶数，得到 {group_size}')
    if K % group_size != 0:
        raise ValueError(f'group-wise 量化要求 K % group_size == 0，'
                         f'得到 K={K}, group_size={group_size}')
    wg = wf.reshape(wf.shape[0], K // group_size, group_size)
    amax = wg.abs().amax(dim=-1)                              # [N, K // G]
    scale = (amax / float(INT4_MAX)).clamp_min(eps)
    q = torch.round(wg / scale.unsqueeze(-1)).clamp_(
        -float(INT4_MAX), float(INT4_MAX)).to(torch.int8)
    return pack_int4(q.reshape(w.shape[0], K)), scale


def _apply_int4_scale(w: torch.Tensor, scale: torch.Tensor,
                      dtype: torch.dtype = torch.bfloat16,
                      group_size: int = None) -> torch.Tensor:
    '''把（已解包的）int4 整数值按 per-channel / group-wise scale 反量化。'''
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
    `unpack_int4(packed) * scale`。

    `scale` 为 `[N, 1]` 时按行广播（per-channel）；为 `[N, K // G]` 时按 K 轴分组
    广播（group-wise，`group_size` 可省，缺省从形状反推）。
    '''
    w = unpack_int4(packed, dtype=torch.float32)
    return _apply_int4_scale(w, scale, dtype, group_size)


def _int4_gemm_torch(a: torch.Tensor, b_packed: torch.Tensor,
                     sa: torch.Tensor, sb: torch.Tensor,
                     group_size: int = None):
    '''退路：解包成 int8，再反量化成 bf16 matmul（与 kernel 数学等价）。'''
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
        '''与 `_int8_gemm_kernel` 相同，只是 B 是打包的 uint8，块内解包成 int8。'''
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        rk2 = tl.arange(0, BLOCK_K // 2)

        a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
        # B: [N, K//2] 的 uint8 行主序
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
        group-wise 的「解包后再算」版本：`b` 已是 int8 `[N, K]`，`sb` 是
        `[N, K // GROUP]`。

        比在 K 循环里现场解包快一倍（tile 内 `tl.interleave` 的布局转换很贵），
        代价是多一次解包 kernel 的读写（`K=768, N=3072` 时约 30 µs）。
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
    '''group-wise GEMM 的「先解包、再算」版本：`b_i8` 是 int8 `[N, K]`。'''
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
    `out = (a_i8 @ unpack(b_u4)ᵀ) × sa × sb (+ bias)`，输出 bf16 `[M, N]`。

    三条 CUDA 快路径（数学等价）：

    - **per-channel**（`sb` 形如 `[N, 1]`）、`fused=False`（默认）：先用一次
      `_unpack_int4_kernel` 把权重解包成 int8，再走 `codon.qat.int8.int8_gemm`。
      本机实测比融合版快 —— int8 dot 的 operand 布局不用在 kernel 内重排，
      解包的 2.4 MB 写回远便宜于在 tile 里 `tl.interleave` 的开销；
    - **per-channel**、`fused=True`：`_int4_gemm_kernel` 在 GEMM 的 K 循环里现场解包，
      省掉一次权重读写，但多出寄存器/SMEM 布局转换（本机更慢，仅作对照）；
    - **group-wise**（`sb` 形如 `[N, K // G]`）：先 `unpack_int4` 解包一次，再走
      `_int8_group_scale_kernel`（K 循环按 G 分块，每块乘本组 scale 累加 float32）。
      比在 tile 里现场解包的版本快约一倍（`M=4096,K=768,N=3072`：0.52 → 0.26 ms）；
      `G < 32` 时 `tl.dot` 的收缩维不够，退回 torch 解包 + bf16 matmul（慢但正确）。
      `group_size` 可省，缺省从 `sb` 形状反推。

    Args:
        a: int8 `[M, K]`，由 `quantize_per_token` 产生。
        b_packed: uint8 `[N, K // 2]`，由 `quantize_weight_int4` 产生。
        sa: `[M, 1]` 激活 scale。
        sb: `[N, 1]` 权重 scale（per-channel）或 `[N, K // G]`（group-wise）。
        bias: 可选 `[N]`（kernel 内 fp32 相加）。
        fused: 是否用「GEMM 内解包」的融合 kernel（只影响 per-channel）。
        group_size: group-wise 的分组大小；不给则按 `sb` 反推。

    Returns:
        bf16 `[M, N]`。
    '''
    assert a.dim() == 2 and b_packed.dim() == 2, 'int4_gemm 只接受二维输入'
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
        # int8 tensor core 的收缩维至少 32：GROUP=16 只能走 torch 退路（慢但正确）。
        if fast and group_size >= 32:
            # 先把权重解包成 int8（join kernel，`K=768, N=3072` 约 30 µs），再走
            # 「int8 dot + 每组 scale」。比在 K 循环里现场解包快约一倍：tile 内的
            # `tl.interleave` 布局转换贵，解包的一次读写便宜。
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
    带动态量化的 W4A8 线性层（fake-quant 前向）：`x` 任意 `[..., in]`，`weight` 为 `[out, in]`。

    激活在本次调用内量化到 int8、权重在本次调用内量化到 int4 并打包，输出 bf16。
    梯度不经过本函数——需要反向时用 `codon.qat.Int4Linear`。
    '''
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    xq, sx = quantize_per_token(x2)
    wp, sw = quantize_weight_int4(weight, group_size=group_size)
    out = int4_gemm(xq, wp, sx, sw, bias=bias, group_size=group_size)
    return out.reshape(*shape[:-1], weight.shape[0])
