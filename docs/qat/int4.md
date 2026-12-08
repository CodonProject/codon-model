# INT4 QAT（W4A8）

把权重量化到 **4 bit**、激活保持 **8 bit** 的量化感知训练（QAT）路径。权重显存是
bf16 的 1/4、int8 的 1/2；在本机（RTX 5070，无 int4 tensor core）上，**速度与
bf16/int8 基本持平**，收益集中在显存与带宽。

代码在 `codon/qat/` 下：

| 文件 | 内容 |
|---|---|
| `codon/qat/int4.py` | 打包/解包、per-channel int4 权重量化、W4A8 GEMM（Triton + torch 退路） |
| `codon/qat/int4_linear.py` | `Int4Linear`（QAT 线性层、STE 反向、冻结快路径）、`int4_fast_path_enabled` |
| `codon/qat/policy.py` | `QATPolicy(bits=4)`、`apply_qat_by_name`、`qat_summary` |

## 为什么是 W4A8

- **权重静态**：per-channel 对称 int4（`[-7, 7]`，`scale = amax / 7`）可以靠训练吸收误差；
- **激活动态**：int4 只有 15 个电平，per-token 再切 per-group 也难保住精度，所以激活
  沿用 int8（`quantize_per_token`），误差留在 ~1%；
- **没有 int4 tensor core**：GEMM 的做法是「把 4-bit 解包成 int8 → int8 tensor core」，
  FLOPs 与 int8 相同，真正的收益是权重带宽减半。

## 量化口径与打包

权重 `[N, K]` → `uint8 [N, K//2]`，相邻两个 K 下标打进一个字节：

```
packed[..., i] = (q[..., 2i] + 8) | ((q[..., 2i+1] + 8) << 4)
```

`+8` 是 offset-binary（nibble 值落在 `[0, 15]`，全是合法码点，`>> 4` 是逻辑右移）。
打包要求 `K` 为偶数；走 int8 tensor core 还要求 `K % 16 == 0`，否则自动退回
「解包 + bf16 matmul」（数学等价，只是慢）。

**scale 的粒度**有两种（`Int4Linear(group_size=...)` / `QATPolicy.ffn(bits=4, int4_group_size=...)`）：

| 形式 | scale 形状 | 适用 |
|---|---|---|
| per-channel（默认，`group_size=None`） | `[N, 1]`：一行一个 `amax` | 最快，误差最大 |
| group-wise（`group_size=G`） | `[N, K//G]`：每 G 个 K 一个 `amax` | 误差小 20–40%，GEMM 略慢 |

`G` 越小误差越小、scale 流量和 GEMM 内的 float32 累加越多；本机 `G=128/64` 基本
免费、`G=32` 起明显变慢、`G < 32` 时 `tl.dot` 的收缩维不够（要求 ≥32），只能退回
torch 解包 + bf16 matmul。要求 `G` 为正偶数且整除 `K`。

```python
from codon.qat import quantize_weight_int4, dequantize_int4, int4_gemm, unpack_int4

packed, scale = quantize_weight_int4(weight)              # uint8 [N, K//2], float32 [N, 1]
packed, scale = quantize_weight_int4(weight, group_size=64)  # scale [N, K//64]
w = dequantize_int4(packed, scale, group_size=64)         # bf16 [N, K]（误差量级见下）
out = int4_gemm(x_i8, packed, sx, scale, group_size=64)   # W4A8，输出 bf16
```

## 数值

随机高斯权重（`K=768`，`mean|Δ|/mean|w|`）：

| 量化 | 权重相对误差 | W4A8 输出相对误差（vs bf16） |
|---|---|---|
| int8（W8A8） | ~0.4% | 1.10–1.17% |
| int4 per-channel | 15.05% | 13.89% |
| int4 group-wise `G=128` | 12.57% | 11.75% |
| int4 group-wise `G=64` | **11.45%** | **10.78%** |
| int4 group-wise `G=32` | 10.19% | 9.73% |
| int4 group-wise `G=16` | 8.73% | 8.56% |

量级符合 4-bit 的预期（`1/7/2 ≈ 7%` 每元素，聚合到输出上稳定在 10–15%）；group-wise
把「一行最大值决定整行步长」摊到 G 个元素上，误差降到 3/4 左右但到不了 int8。
输出 cos 在 per-channel 下已 ≥ 0.98。QAT 的作用是让网络在训练中适应这个误差；
**路由器、QK-norm、value-residual 门、HC 参数**在 `QATPolicy` 里永远保持 bf16
（见 [int8 文档](int8.md#策略qatpolicy)）。

## 性能

### 单个 GEMM（bf16 输入，`min-of-5`）

| M, K, N | bf16 | int8 | **int4** | int4 / bf16 |
|---|---|---|---|---|
| 4096, 768, 3072 | 0.429 | 0.187 | **0.231** | 1.86× |
| 8192, 768, 3072 | 1.079 | 0.379 | **0.465** | 2.32× |
| 512, 2048, 2048 | 0.153 | 0.055 | **0.063** | 2.41× |
| 4096, 768, 768 | 0.137 | 0.053 | **0.062** | 2.21× |
| 2048, 192, 3072 | 0.074 | 0.035 | 0.054 | 1.38× |

int4 = int8 + 一次解包 kernel（`K=768` 时 ~21 µs，占 10–30%）。解包 kernel 用
`tl.join(lo, hi)` 拼成连续的 `[BLOCK, 2]` 再 store；分别写 `2*offs` / `2*offs+1`
是非合并写，**实测慢 10 倍**（0.22–0.31 ms vs 0.026–0.030 ms）。

`int4_gemm(..., fused=True)` 走「GEMM 的 K 循环里现场解包」的融合 kernel：省掉一次
权重读写，但 `tl.interleave` 带来的寄存器/SMEM 布局转换反而更贵。实测：
`4096×768×3072` 0.35–0.40 ms（unpack 路径 0.23）、`512×2048×2048` 0.093（unpack 路径
0.063）—— 保留作对照，默认不用。

**group-wise** 的路径同样是「先解包一次，再算」，但累加器要在每个 K 分组乘本组的
`sb[n, g]`：走 `_int8_group_scale_kernel`（int8 dot + 每组 float32 乘加）。早先的
「在 tile 里现场解包 + 分组 scale」版本要 0.49–0.61 ms（`4096×768×3072`），换成
「解包一次 + int8 dot」后降到 0.26 ms —— 和 per-channel 的 0.30 ms 基本持平：

| M, K, N | bf16 | int8 | int4 每通道 | `G=128` | `G=64` | `G=32` |
|---|---|---|---|---|---|---|
| 4096, 768, 3072 | 0.446 | 0.200 | **0.305** | 0.259 | 0.263 | 0.442 |
| 512, 2048, 2048 | 0.144 | 0.076 | 0.170 | 0.169 | 0.180 | 0.227 |
| 4096, 768, 768 | 0.153 | 0.075 | 0.099 | 0.111 | 0.103 | 0.138 |

（预打包权重，`min-of-10`，含解包 kernel；不含「每步从 bf16 master 重量化」的开销。）
`G=64` 因此是「误差降 25%、速度几乎不变」的默认推荐；`G=32` 的 float32 累加变多，
掉回 bf16 附近；`G=16` 直接走 torch 退路（只用于正确性验证）。

### MoE 专家的 gate/up 融合（`fused_gate_up_int4`）

gated-MLP 的 `gate_proj` / `up_proj` 都是 `[H, D]`、吃同一份激活：把两份打包权重沿 N
拼成 `[2H, K/2]`（scale 同理），一次 W4A8 GEMM 后 `chunk(2, -1)`，激活只量化一次。
`codon.block.moe.MoE._expert_forward` 在检测到「两个投影都是 int4」时自动走这条路径
（与 int8 的 `fused_gate_up` 对称）：

| T=1024, H=2048, D=768 | 时间 |
|---|---|
| bf16 拼接 GEMM（冻结小行时的退路） | 0.359 ms |
| 两次 int4 GEMM | 1.666 ms |
| **`fused_gate_up_int4`** | **1.422 ms（1.17×）** |

数值与两次独立 GEMM 逐位一致（`rel 0.000e+00`，激活量化与权重打包完全相同，只是
GEMM 的 N 更大）；冻结且行数 < 1024 时退回 bf16 拼接 GEMM，语义不变。

### 层级（训练 fwd+bwd，bf16，MoE `E=8, H=2048`，42.5M）

| T | bf16 | int8 | int4 |
|---|---|---|---|
| 256 | 6.09 ms | 5.43（1.12×） | 5.25（**1.16×**） |
| 512 | 7.20 | 6.57（1.10×） | 6.52（1.10×） |
| 1024 | 6.21 | 6.37（0.97×） | 6.65（0.93×） |
| 2048 | 11.48 | 10.12（1.13×） | 10.98（1.05×） |

MoE 层本身是 launch 受限（路由 + 逐专家小 GEMM），量化只动其中的投影，所以收益只有
~1.1×。**一个 Hyper 子块 / 2 块整模型**（340.9M）同理：训练步 int4 0.74–0.95× bf16
（`force` 全量化时更差），int8 0.93–1.08×。

### 冻结后推理（MoE 层，no_grad）

| T | bf16 | int8 | int4 |
|---|---|---|---|
| 1 | 0.824 ms | 0.810 | 0.867 |
| 1024 | 1.600 | 1.836 | 2.188 |
| 4096 | 4.877 | 6.142 | 5.479 |

同样打平——本机的瓶颈是 launch 与路由，不是权重带宽。

### 显存（2 块 `HyperStack`，340.9M，127 个量化层）

| 形态 | 打包权重 | scale | 对照 bf16 master |
|---|---|---|---|
| int8 | 190.5 MB | 0.68 MB | 626.2 MB |
| **int4** | **95.2 MB** | 0.68 MB | 626.2 MB |

QAT 期间 bf16 master 权重仍需保留（STE 更新用）；**部署时**用
`export_int4_weight()` / `freeze()` 把 master 丢掉，权重就只有 95 MB（vs bf16 626 MB）。

## 用法

```python
from codon.qat import Int4Linear, QATPolicy, apply_qat_by_name, qat_summary

# 1) 整模型替换（只量化 FFN，路由器/norm/HC 保持 bf16）
apply_qat_by_name(model, QATPolicy.ffn(bits=4))
print(qat_summary(model))     # {'quant_layers': ..., 'int4_layers': ..., 'ratio': ...}

# 1b) 想压低 4-bit 的误差：每 64 个输入通道一个 scale
apply_qat_by_name(model, QATPolicy.ffn(bits=4, int4_group_size=64))

# 2) 单层替换
layer = Int4Linear.from_linear(nn.Linear(768, 3072))
layer = Int4Linear.from_linear(nn.Linear(768, 3072), group_size=64)

# 3) 训练若干步（STE：量化视作恒等，反向用反量化后的权重）
loss = model(x).output.float().pow(2).mean()
loss.backward(); opt.step()

# 4) 导出/部署：权重压成 int4 常量，之后每步不再打包
for m in model.modules():
    if isinstance(m, Int4Linear):
        m.freeze()
packed, scale, bias = export_int4_weight(m)
```

在 `BasicBlock` / `HyperStack` 上直接开：

```python
block = BasicBlock(qat='ffn', qat_bits=4)     # 或 HyperStack(..., qat='ffn', qat_bits=4)
```

`qat` 的取值与 int8 相同（`'ffn'` / `'attn'` / `'ffn+attn'` / `'all'`），`qat_bits`
只换位宽。

## 快路径门限

- `int4_fast_path_enabled(in_features, out_features)`：`out_features >= 256` 且
  `in_features % 16 == 0`（且为偶数）。窄层（如 GQA 的 k/v 投影 `N=192`）走 bf16，
  因为「量化 + 打包 + 解包 + GEMM」的多次 launch 比一次 `F.linear` 贵。
  `force_int4=True` 可强制。
- **冻结后**：`M < 1024` 行（decode / 短 prefill）回退 bf16 master 权重——
  解包 + GEMM 的 launch 开销在 M 小时不划算；`force_int4` 会让它强制走量化路径。
- MoE 专家的 `gate`/`up` 融合（`fused_gate_up_int4`）要求两个投影同形状、同
  `group_size`；冻结小行时退回 bf16 拼接 GEMM，这时与两次独立投影的结果逐位一致。
- group-wise 的 CUDA 快路径要求 `G >= 32` 且 `G` 整除 `K`、`K % 16 == 0`；否则走
  torch 退路（解包 + bf16 matmul）。

## 实现备注

- **反向是 STE**：前向用「量化 + 打包 + 解包」后的权重做 W4A8 GEMM，反向把这一串
  视作恒等，用反量化后的权重算 `grad_x` / `grad_weight`。所以梯度与 bf16 直算不是逐位
  一致（量化误差本身就在），但方向正确、数值有限。
- `save_int4_activations=True` 只保存 int8 量化后的输入（省一半激活显存，梯度略失真），
  与 int8 的 `save_int8_activations` 同义。
- `from_linear` 的随机初始化在 `torch.random.fork_rng()` 里跑，**不消耗全局 RNG**——
  否则同 seed 的 QAT/baseline 模型后续层权重会不同，数值对照失效。
- 打包是纯 elementwise（`K=768` 约 20 µs/层）：QAT 每步都会重打包（权重每步都变），
  这是 int4 在训练态比 int8 略慢的原因；冻结后不再发生。层内测量（含每步重量化）：
  bf16 0.445 ms / int4 每通道 0.619 / `G=64` 0.645（`M=4096, K=768, N=3072`）——
  量化开销主导，group-wise 的额外 GEMM 成本被掩盖。
- group-wise 的 scale 在打包时一起产生；解包 kernel 只处理 int4 权重，scale 在 GEMM
  的 K 循环里按组读（`sb[n, g]`）。

## 什么时候用

| 场景 | 建议 |
|---|---|
| 显存/带宽受限的推理（权重占大头） | **用**：打包权重 1/4（vs bf16）/ 1/2（vs int8） |
| 追求训练/推理**速度** | 不用：本机没有 int4 tensor core，速度与 bf16/int8 持平 |
| 大 M 的 dense 投影（prefill） | 可用：单 GEMM 1.9–2.4× bf16（与 int8 同量级、慢 15–20%） |
| 想让 4-bit 的误差接近 8-bit | 用 `group_size=64`（误差 −25%，速度与 per-channel 持平） |
| MoE 这类 launch 受限的层 | 收益可忽略，误差却更大——优先 int8 或 bf16 |
