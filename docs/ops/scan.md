# Parallel Scan 算子（Triton）

实现位于 `codon/ops/scan.py`，通过 `codon.ops` / `codon.ops.scan` 导出。两个一阶线性递推的
并行前缀扫描（parallel prefix scan），都是「每一步依赖上一步」的串行循环，但复合算子结合律成立，
可以在 Triton 里一次 kernel launch 算完。

```python
from codon.ops import parallel_scan, linear_recurrence_scan

# 逐元素仿射递推 s_t = a_t * s_{t-1} + b_t
states = parallel_scan(a, b, s0)              # (..., L, D)

# 矩阵递推 S_{i+1} = A_i @ S_i + B_i（与 codon.ops.attn_cuda.linalg 同契约）
P, S_final = linear_recurrence_scan(A, B, S0)  # P: (..., N, Dk, Dv), S_final: (..., Dk, Dv)
```

## `parallel_scan(a, b, s0=None, backend='auto')`

求解 `s_t = a_t * s_{t-1} + b_t`（`t = 0..L-1`），返回包含初态的 `s_t`（`(..., L, D)`）。

| 参数 | 形状 | 说明 |
| --- | --- | --- |
| `a` | `(..., L, D)`，或 `(..., L, 1)` / `(..., L)` | 衰减；后两种形式在所有 `D` 个通道间共享同一个标量 |
| `b` | `(..., L, D)` | 输入项 |
| `s0` | `(..., D)`（可广播） | 初始状态；`None` 表示全 0 |
| `backend` | `'auto'` / `'triton'` / `'torch'` | `auto`：CUDA + Triton + fp16/bf16/fp32 走 Triton，否则走 torch 顺序参考实现 |

实现要点：

- **前向**：`tl.associative_scan` 对序列按 `BLOCK_L` 分块做块内扫描（复合算子
  `(a_L, b_L) ∘ (a_R, b_R) = (a_L a_R, b_R + a_R b_L)`），块与块之间的状态 `h`
  留在寄存器里传递；`BLOCK_L, BLOCK_D` 按共享内存上限自动选（见 `_affine_block_config`）。
  `a` 为广播形状时走 `A_BROADCAST` 分支，省掉一遍 `a` 的读流量。
- **反向（解析）**：`G_t = dout_t + a_{t+1} G_{t+1}`（`G_L = 0`）用同一个 `tl.associative_scan`
  的 `reverse=True` 从尾部倒扫；`grad_b = G`，`grad_a = G_t * s_{t-1}`（`s_{-1} = s0`），
  广播的 `a` 对 `D` 维求和。
- **torch fallback**：`parallel_scan_reference` 是逐 token 的 Python 循环，任意设备可跑且可微，
  同时作为测试 oracle。

## `linear_recurrence_scan(A, B, S0=None, backend='auto')`

求解 `S_{i+1} = A_i @ S_i + B_i`（`i = 0..N-1`），返回 `(P, S_final)`：

- `P[..., i] = S_i`，即第 `i` 个 chunk 的**入口**状态，`(..., N, Dk, Dv)`；
- `S_final` 是最后一个 chunk 后的状态，`(..., Dk, Dv)`。

这是 KDA / GDN chunk 实现里的跨 chunk 状态递推。KDA / GDN 的 chunk 算子直接从
`codon.ops.scan` 导入本实现（`from ..scan import linear_recurrence_scan`），
`codon.ops.attn_cuda.linalg` 里不再保留副本：

```python
from codon.ops import linear_recurrence_scan  # drop-in
```

实现要点：

- **前向**：一个 program 负责 `(一个 batch, 一个 V 分块)`，状态 tile `[BLOCK_K, BLOCK_V]`
  常驻寄存器，沿 `N` 顺序推进，每步 `S = tl.dot(A_i, S, input_precision='ieee') + B_i`。
  `BLOCK_K` 必须覆盖完整 `Dk`（同一 program 的输出行依赖全部输入行）；`BLOCK_V` 与 warp 数
  按 `Dk` 选取（见 `_LinearRecurrenceScan._config`）。显式指定 `'ieee'` 避免 TF32 截断累加器
  破坏 chunk 算子的 fp32 精度。
- **反向（解析）**：反向 kernel 从 `N-1` 倒序推进 `G_i = dP_i + A_i^T G_{i+1}`
  （`G_N = dS`），顺带把每个 `G_{i+1}` 写入缓冲；之后一次 batched matmul 得
  `dA_i = G_{i+1} P_i^T`，`dB_i = G_{i+1}`，`dS0 = G_0`。
- **torch fallback**：`_torch_linear_recurrence_scan` 是 `log2(N)` 轮 batched matmul 的
  Hillis-Steele doubling（与 core 实现同思路），支持任意 batch 维且可微；
  `linear_recurrence_scan_reference` 是顺序 oracle。

## 配置与回退

| 输入 | `backend='auto'` 行为 |
| --- | --- |
| CUDA + Triton + fp16/bf16/fp32 | Triton kernel（带解析 backward） |
| CPU / MPS / float64 | torch fallback（可微） |
| 导出中（`codon.ops.meta.is_exporting()` 或 FakeTensor / meta 张量：TorchScript tracing / ONNX / `torch.export`） | 不论 `backend` 取值都强制 torch fallback，保证图可追踪 |
| `backend='triton'` 但不满足条件 | 抛 `RuntimeError` |
| `backend='torch'` | 强制 torch fallback |

- 空输入（`L=0` / `N=0` / 0 长度 batch）返回空张量或原状态 `S0`，不 launch kernel。
- 两个算子都支持任意 batch 广播、非 2 的幂的 `L` / `D` / `Dk` / `Dv`。
- 数值约定：Triton 路径内部以 fp32 累加，输出 cast 回输入 dtype（`linear_recurrence_scan`
  与 core 一样输出 cast 到 `A.dtype` 的 promote 结果）；torch fallback 对 fp64 保持 fp64。

## 基准

机器：RTX 5070 Laptop（Blackwell, 12.0），torch 2.13.0+cu132，Triton 3.7.1，CUDA。
计时为 `torch.cuda.synchronize()` + 壁钟平均（前向 warmup 10 / 迭代 50；反向 5 / 30），
数值误差为与参考实现的最大绝对误差。

### `parallel_scan`（`s0` 给定，fp32）

| L | D | B | Triton fwd | torch 顺序参考 | 加速（fwd） | Triton fwd+bwd | max err |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 128 | 8 | 85.5 us | 14.6 ms | 171x | 384.8 us | 9.5e-07 |
| 1024 | 128 | 8 | 124.9 us | 56.3 ms | 451x | 570.7 us | 9.5e-07 |
| 2048 | 256 | 8 | 357.1 us | 107.4 ms | 301x | 1389.5 us | 9.5e-07 |
| 2048 | 1024 | 4 | 390.2 us | 111.8 ms | 286x | 1810.5 us | 1.4e-06 |
| 2048 | 2048 | 1 | 351.0 us | 102.4 ms | 292x | 1331.9 us | 9.5e-07 |

> 基线是 torch 顺序循环（fallback/reference，一次 `L` 步 Python 循环），不是调优过的并行基线；
> 这组数字反映的是「省掉 `L` 次 launch / 同步」的收益。

### `linear_recurrence_scan`（fp32，对比原 torch Hillis-Steele 实现）

| N | Dk | Dv | B | core fwd | Triton fwd | fwd 加速 | core fwd+bwd | Triton fwd+bwd | 加速 | max err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 64 | 64 | 8 | 693.6 us | 108.5 us | 6.4x | 2759.5 us | 605.9 us | 4.6x | 2.9e-06 |
| 16 | 128 | 128 | 8 | 2354.5 us | 1068.1 us | 2.2x | 6759.9 us | 2696.2 us | 2.5x | 4.8e-06 |
| 32 | 128 | 128 | 8 | 6070.9 us | 1969.3 us | 3.1x | 16858.1 us | 4970.1 us | 3.4x | 5.7e-06 |
| 64 | 128 | 128 | 8 | 13602.0 us | 3022.4 us | 4.5x | 41941.9 us | 8179.5 us | 5.1x | 5.3e-06 |
| 32 | 128 | 128 | 32 | 21772.7 us | 5338.7 us | 4.1x | 68849.4 us | 18174.1 us | 3.8x | 5.3e-06 |

## 测试

```bash
python test/test_scan.py
```

覆盖：前向 / 反向与参考实现一致（CPU torch 与 CUDA Triton）、`a` 广播、任意 batch 维与
非 2 的幂形状、`s0=None`、空长度 / 空 batch、bf16、`torch.autograd.gradcheck`、
`backend='triton'` 在非 CUDA 上报错、`is_exporting()`（mock 与真实 `torch.jit.trace`）下的
torch fallback，以及 gdn / kda 直接复用 `codon.ops.scan.linear_recurrence_scan`。
