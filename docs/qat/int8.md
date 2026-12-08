# INT8 Quantization (W8A8)

`codon/qat/` 下的三个文件：手写 Triton int8 kernel（融合量化与反量化）、
可以直接塞进训练流程的 QAT 线性层，以及「哪些层量化」的策略。

## 模块布局

| 文件 | 内容 | 依赖 |
| --- | --- | --- |
| `codon/qat/int8.py` | `quantize_per_token` / `quantize_per_channel` / `dequantize` / `int8_gemm` / `w8a8_linear`、两个 Triton kernel、`HAS_TRITON` | 只有 torch / triton |
| `codon/qat/int8_linear.py` | `Int8Linear`（STE 反向）、四种融合 matmul、`fused_gate_up`、`export_int8_weight`、窄层/行数启发式（`int8_fast_path_enabled` / `int8_pair_enabled`） | `codon.qat.int8` |
| `codon/qat/policy.py` | `QATPolicy`（`ffn()` / `attention()` / `ffn_and_attention()` / `full()`，`bits=8|4`，int4 另有 `int4_group_size`）、`apply_qat_by_name` / `apply_qat`（`apply_int8_qat*` 是旧名字）、`qat_summary` | `codon.qat.int8_linear`、`codon.qat.int4_linear` |

`codon/qat/__init__.py` 把三块全部 re-export，所以推荐 `from codon.qat import ...`。
旧路径 `codon.block.int8_linear` / `codon.ops.int8` / `codon.block.QATPolicy`
仍然可用（`codon/block/__init__.py` 与 `codon/ops/__init__.py` 里做了转发），
但新代码请用 `codon.qat`。

> 4-bit 权重（W4A8）见 [INT4 Quantization](int4.md)：接口完全对称
> （`Int4Linear` / `QATPolicy(bits=4)` / `apply_int4_qat_by_name`），显存降到 1/4，
> 但本机速度与 int8/bf16 持平。

## 结论先说

在本机 **RTX 5070 Laptop（8 GB, sm_120, torch 2.13.0+cu132, triton 3.7.1）** 上，bf16 参数：

- GEMM 本身：int8 kernel **2.5×** 于 `torch.matmul`（`M=8192, K=768, N=3072`）；
- 端到端 `Int8Linear` 前向（含激活量化）：**1.46–2.35×**；
- 数值误差：per-token 激活 + per-channel 权重，随机高斯输入下相对误差 **0.9–1.0%**。

但是 —— **int8 的收益全部来自「融合」**：

| 做法 | `M=8192, K=768, N=3072` |
| --- | --- |
| bf16 `torch.matmul` | 4.88 ms |
| `torch._int_mm` + 独立反量化 | **11.98 ms（0.41×，比 bf16 还慢）** |
| 本文件的融合 kernel | **2.05 ms（2.38×）** |

`_int_mm` 只给 int32 结果，反量化（`× scale`）要再走一趟 elementwise，
读写 25M 个 float32 的开销把 tensor core 的 2× 全部吃掉。所以：**int8 必须自定义 kernel**。

## 两个 kernel 的实测分解

`M=8192`，bf16 输入，`qA` = 激活量化，`gemm` = int8 GEMM，speed = bf16 / (qA + gemm)：

| K | N | bf16 | qA | gemm | 合计 | speed |
| --- | --- | --- | --- | --- | --- | --- |
| 768 | 3072 | 4.84 | 0.18 | 1.92 | 2.11 | **2.30×** |
| 3072 | 768 | 5.01 | 1.31 | 2.62 | 3.93 | **1.28×** |
| 2048 | 3072 | 12.67 | 0.84 | 5.12 | 5.96 | **2.13×** |
| 3072 | 2048 | 10.51 | 1.16 | 6.32 | 7.48 | **1.41×** |

`Int8Linear` 前向（median of 5 rounds，`frozen` = 权重预量化的推理路径）：

| M | K | N | bf16 | QAT | frozen | speed | rel-err |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8192 | 768 | 3072 | 3.12 | 1.49 | 1.75 | 1.78× | 0.90% |
| 4096 | 768 | 3072 | 2.45 | 1.06 | 1.04 | 2.35× | 0.90% |
| 1024 | 768 | 3072 | 0.61 | 0.39 | 0.32 | 1.93× | 0.89% |
| 8192 | 3072 | 768 | 4.96 | 3.43 | 3.39 | 1.46× | 0.97% |

瓶颈从来不是 GEMM，而是**激活量化**：torch 版 `quantize_per_token`（5–6 个 kernel）在
`K=3072` 时要 9.89 ms，比整个 bf16 matmul 还贵；换成融合 kernel 后 1.31 ms。

### 整块与整步（SwiGLU `768 → 2048 → 768`，bf16）

| M | 前向 bf16 | 前向 int8 | 加速 | 训练步 bf16 | 训练步 int8 | 加速 |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 6.38 | 3.64 | **1.75×** | 18.93 | 16.90 | 1.12× |
| 1024 | 1.66 | 1.05 | **1.58×** | 4.28 | 3.57 | 1.20× |

一个训练步里是 1 次前向 GEMM + 2 次反向 GEMM；int8 只加速前向那 1/3，反向仍是 bf16
（STE），所以整步收益被摊薄到 10–20%。想让训练也吃到 2×，得把量化融进「生产者」
（前一层的 epilogue 直接把激活写成 int8），或者只在推理/prefill 用 int8。

> 显卡跑分抖动很大（同一配置 ±30%），上表是同一轮内交替测量取中位数；
> 数量级可信，小数位不可信。

## 实现

### 1. `_quantize_per_token_kernel`（`codon/qat/int8.py`）

一行一个 program，两次扫过该行：先求 `amax`，再写回 int8 与 `scale`。

```python
row = tl.program_id(0)
for b in tl.static_range(NBLOCKS):      # 第 1 趟：行内 amax
    v = tl.load(x_ptr + base + cols, mask=cols < K, other=0.0)
    amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
scale = tl.maximum(amax, EPS) / 127.0
for b in tl.static_range(NBLOCKS):      # 第 2 趟：量化
    q = tl.minimum(tl.maximum(_libdevice.rint(v * inv), -127.0), 127.0)
    tl.store(q_ptr + base + cols, q.to(tl.int8), mask=cols < K)
```

流量是 `2×K×2B + K×1B`（读两次、写一次），而 torch 版要读写十几趟。
`K >= 256` 且 CUDA 时自动启用，否则退回 torch 实现（数值一致，允许 1 个整数步的舍入差异）。

### 2. `_int8_gemm_kernel`

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
for _ in range(0, tl.cdiv(K, BLOCK_K)):
    a = tl.load(a_ptrs, ...)                       # int8 [BLOCK_M, BLOCK_K]
    b = tl.load(b_ptrs, ...)                       # int8 [BLOCK_N, BLOCK_K]
    acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)   # ← 必须显式写 out_dtype
out = acc.to(tl.float32) * sa[:, None] * sb[None, :]        # ← 反量化融进 epilogue
if HAS_BIAS:
    out += tl.load(bias_ptr + rn, ...)[None, :]
tl.store(c_ptrs, out.to(tl.bfloat16), ...)
```

- A `[M, K]`、B `[N, K]` 都是行主序，B 在 kernel 内 `tl.trans`（不必预转置）；
- int32 累加：`±127² × K`，`K ≤ 1.3e5` 不溢出；
- bias 用 `HAS_BIAS: tl.constexpr` 分叉，无 bias 时不额外启动 kernel。

### 3. 冻结推理路径

`Int8Linear.freeze()` 把 bf16 master 权重压成 int8 buffer（`persistent=False`，不进 state_dict），
之后前向跳过权重量化；`unfreeze()` 回到 QAT。冻结前后的输出**逐位一致**
（同一份权重、同一量化口径），有单测覆盖。

## 怎么自己写 int8 kernel：checklist

1. **K 必须 16 对齐**，否则退回 bf16（本模块自动判断，`K % 16 == 0`）；
2. **`tl.dot(..., out_dtype=tl.int32)` 必须显式写**。不写就会撞
   `assert acc.type.shape == ret_ty.shape and acc.type.element_ty == out_dtype`
   （`triton/language/semantic.py` 里默认 `out_dtype` 是 float32）；
3. **舍入用 `triton.language.extra.cuda.libdevice.rint`**，它是 round-half-to-even，与 `torch.round` 一致；
   Triton 3.7 的 `tl.math` 里没有 `round`；
4. **反量化放 epilogue**（`acc.to(tl.float32) * sa * sb`），别返回 int32 再单独乘；
5. **量化也放 kernel 里**（fused amax），否则 elementwise 会成为瓶颈（上面的 9.89 → 1.31 ms 就是这一条）；
6. 三块 `BLOCK_M/N/K` 都取 16 的倍数；`M` 小（< 1024）时 int8 不划算，量化开销摊不掉；
7. Windows 沙箱里 `triton` 默认缓存目录可能不可写（`PermissionError: [WinError 5]`），
   设 `TRITON_CACHE_DIR` / `TEMP` 到可写路径。

## QAT 用法

```python
from codon.qat import apply_int8_qat

n = apply_int8_qat(moe)          # nn.Linear -> Int8Linear，跳过含 'gate'/'router' 的层
# ... 正常训练；反向是 STE（前向量化，梯度按 bf16 全精度回传）
moe.eval()
for m in moe.modules():
    if hasattr(m, 'freeze'):
        m.freeze()
# 推理；也可用 export_int8_weight(m) 拿 (int8 权重, scale, bias) 自己部署
```

要点：

- **路由器必须保持高精度**（`apply_int8_qat` 默认跳过 `gate` / `router`），
  否则 top-k 选择会被量化噪声打乱；
- 梯度是 STE：`dx = dy · W`、`dW = dyᵀ · x`，都用 bf16 master，不做 int8 反传；
- 训练侧**不减参数量**：bf16 master（2 B/param）+ 梯度 + 优化器状态仍然存在，
  这是 QAT 的固有成本；
- `save_int8_activations=True` 让反向只保存 int8 输入（1 B/元素，而非 bf16 的 2 B），
  省一半「该层输入激活」，代价是梯度经过一次量化噪声（单测覆盖）；
- 与 `codon/block/codebook.py` 的 LFQ 无关——那是表示学习的离散化，不是推理量化。

## 在 HyperStack 上开选择性 QAT：只量化 FFN，重要的留住 bf16

`codon/exp/block/hyper_lastest.py` 的 `HyperStack` / `BasicBlock` 带一个 `qat` 开关，
它走的是按**全路径**判定策略的 `apply_int8_qat_by_name`：

```python
from codon.exp.block.hyper_lastest import HyperStack

model = HyperStack(num_blocks=4, dim=768, qat='ffn')   # 只量化 FFN 投影
model.qat_summary()
# {'int8_layers': 62, 'int8_params': ..., 'total_params': ..., 'ratio': 0.93, 'layers': [...]}
```

三种模式：

| `qat` | 量化的 Linear | 保持 bf16/fp32 的部分 |
| --- | --- | --- |
| `'none'` | 无 | 全部（默认，零回归） |
| `'ffn'` | 专家 `fc1`/`fc2`（或门控专家 `gate_proj`/`up_proj`/`down_proj`）、Coda 的 `gate_up_proj`/`down_proj` | attention 投影、路由器 `gate`、norm、HC、value-residual |
| `'attn'` | attention 的 q/k/v/o 投影 | FFN、路由器、norm、HC、value-residual、`g_proj`（sigmoid 门） |
| `'ffn+attn'` | 上面两组 | 路由器、norm、HC、value-residual、`g_proj` |
| `'all'` | 除路由器、norm、HC、value-residual 外的所有线性层 | 路由器、norm、HC、value-residual |

窄层（`out_features < 256`，例如 `head_dim` 很小的 k/v 投影）会自动回落到 bf16
直算——量化开销比 GEMM 本身还大。需要强制（例如做数值对照）时，给策略加
`force_int8=True`（或直接设 `Int8Linear.force_int8 = True`）：

```python
policy = QATPolicy.ffn(force_int8=True)   # 忽略窄层启发式
```

也可以自己写策略：

```python
from codon.qat import QATPolicy, apply_int8_qat_by_name

policy = QATPolicy(
    include=('ffn', 'attn.q_proj', 'attn.o_proj'),
    exclude=('router', 'norm', 'hc_', 'v_res'),
)
n = apply_int8_qat_by_name(model, policy)     # 幂等：已量化的层不会被二次替换
```

为什么这么切：

- **FFN 是大头**：一个 block 的 FFN 占 94–99% 参数（见 [MoE Training Memory](moe_memory.md)），
  int8 GEMM 的收益几乎全在这里；
- **路由器 / norm / HC / value-residual 是「小但关键」**：参数量微不足道，
  量化只会引入 top-k 抖动、破坏残差流的数值尺度，收益为零；
- **attention 投影**（`q_proj` 等）在 KDA 路径上还要进 conv/归一化，
  对量化噪声比 FFN 敏感，默认留在 bf16（`'ffn'`），需要再压才开 `'all'`。

两条工程注意：

1. 替换发生在 `nn.Linear` 上，所以**必须在模型构建完之后**再换；
   `HyperStack` 在 `BasicBlock.__init__` 末尾做这件事，且整体包在
   `torch.random.fork_rng()` 里 —— 否则 `Int8Linear.__init__` 的随机初始化会平移全局 RNG，
   让「同 seed 的 QAT 模型与 baseline 模型」后续层权重对不上，数值对照失去意义（已修）。
2. 开 QAT 后 `state_dict` 的 key 不变（`Int8Linear` 用 `weight`/`bias` 同名），
   所以 baseline 权重可以直接 `load_state_dict`；int8 的量化 buffer 是
   `persistent=False`，不会污染 checkpoint。

训练行为：反向是 STE，master 权重仍是 bf16/fp32；**显存不降**（参数、梯度、优化器状态照旧），
收益只是前向 GEMM 变快。实测见下文「训练步」一行——整步只快 10–20%，
因为一个训练步里 int8 只加速前向那 1/3 的 GEMM。

两个本机实测的边界（RTX 5070 Laptop 8 GB，用于判断「值不值得」）：

- **显存完全不变**：同一 `HyperStack`（18.9M 参数、`num_streams=4`、`moe_num_experts=6`）
  在 `qat='none'/'ffn'/'all'` 三档下 `max_memory_allocated` 都是 **2.078 GB**（差 < 1 MB）。
  QAT 只换 GEMM，不换参数/梯度/优化器状态——这条是 QAT 在训练侧的硬边界。
- **KDA 的 chunk 路径接受 bf16 输入**：`chunk_kimi_delta_rule` 内部统一升 fp32
  （CUDA 的 `triangular_solve_cuda` 不支持 bf16），出口回落原 dtype；块内衰减核已改成
  按 2 的幂二分的 batched matmul（见 [KDA / GDN](kda.md)），
  `L=512` 实测 ~2.7 ms、`L=2048` ~4.8 ms（B=1, H=8, D=128, fp32 输入）。所以
  「QAT + bf16 训练」在 KDA 层已不再被迫走 fp32；不过评估 QAT 收益仍建议用 MoE FFN
  微基准，不要用全栈计时。

## MoE 专家：`gate` / `up` 投影融合

`MoE._expert_forward` 原本把 `gate_proj.weight` 与 `up_proj.weight` `cat` 成一次
bf16 GEMM（见 [MoE](moe.md) 的 sorted bucketing）。这个「快路径」有个坑：
`qat='ffn'` 把 `gate_proj` / `up_proj` 换成 `Int8Linear` 之后，`_expert_forward`
仍然只读 bf16 master 权重 —— **端到端 int8 实际上被完全绕开了**，收益为 0。

现在 `_expert_forward` 检测到两个投影都是 `Int8Linear`（且过了
`int8_pair_enabled`）就改走 `fused_gate_up`：

```python
from codon.qat import fused_gate_up

gate, up = fused_gate_up(expert.gate_proj, expert.up_proj, x)   # 一次 int8 GEMM
out = expert.down_proj(expert.act(gate) * up)
```

- `_Int8MatmulPair` / `_Int8MatmulPairFrozen`：激活只量化一次，两个权重各自
  per-channel 量化后 `cat` 成 `[2N, K]`，一次 `int8_gemm` 出 `[gate; up]`，
  反向按 STE 拆回两个权重 + 输入。
- 与「两次 `Int8Linear` 前向」**逐位相同**（`max|Δ| = 0`，`cos = 1.0`），冻结前后也一致。

### 交叉点：瓶颈是 kernel launch，不是 tensor core

逐专家拆开（RTX 5070 Laptop 8 GB，bf16 输入，`K=768, N=2048`（gate/up 合起来
`N=4096`）+ `down` 的 `K=2048, N=768`，min-of-10，同一进程内对比）：

| 行数 M | 1 | 4 | 16 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| int8 / bf16 | 0.22× | 0.25× | 0.12× | 0.17× | 0.21× | 0.36× | 0.66× | **1.33×** | 2.02× | 2.24× |

int8 侧有一个约 **0.19 ms 的固定地板**：激活量化 + GEMM + `chunk` / bias 加
是 3–4 次 kernel，Windows/WDDM 下每次 launch ≈40–50 µs；bf16 `F.linear` 只有
一次。**交叉点在每个专家约 1024 行**（8 专家 / top-2 时 ≈4k token）。

试过把 `int8_gemm` 换成 `torch._int_mm` + 独立 fp32 epilogue，**否决**：
`_int_mm` 要求 `M > 16`（`M=4` 直接报
`RuntimeError: self.size(0) needs to be greater than 16, but got 4`），且反量化要走
`134 MB` fp32 中间量的 4–5 趟 elementwise，实测比现有融合 kernel 慢 **3–7×**
（`8192×768×4096`：triton 0.486 ms vs `_int_mm` 路径 3.448 ms）。现有 Triton 融合
kernel 保留（`codon/qat/int8.py` 未改）。

### 冻结后的自动门控（`_INT8_FROZEN_MIN_ROWS`）

`Int8Linear.freeze()` 之后，`forward` 会数行数
`rows = hidden_states.numel() // in_features`：

- `rows >= 1024`：走 `_Int8MatmulFrozen`（只量化激活，读 int8 buffer）；
- `rows < 1024`（decode / 短 prefill）：退回 bf16 master 权重
  `F.linear(hidden_states, self.weight.detach(), None)`，避免 3–4 次 launch；
- `force_int8=True` 可以强制走 int8（测试与微基准用）。

`fused_gate_up` 与 `MoE._expert_forward` 用同一个阈值（`int8_pair_enabled(gate_proj, up_proj, rows=...)`），
小 `M` 时专家退回 bf16 拼接 GEMM。冻结后权重不回传梯度（回退路径用 `.detach()`）。

整块（183.1M `BasicBlock` 参数，`num_streams=4`，8 路由专家 + 1 共享，bf16）：

| 场景 | bf16 | int8（QAT） | int8（frozen） |
| --- | --- | --- | --- |
| FFN @ T=2048（L=512） | 2.48 ms | 5.03（0.49×） | 3.83（0.69×） |
| FFN @ T=8192（L=2048） | 9.50 ms | 7.45（1.27×） | 6.71（1.39×） |
| 整块 prefill L=2048 | 41.87 ms | 50.28（0.83×） | 45.81（0.91×） |
| 整块 decode L=1 | 12.45 ms | 27.43（0.45×） | 20.88（0.60×） |

端到端（2 块 `HyperStack` = 12 子层，bf16，frozen vs bf16）：decode 24.2 → 26.8 ms
（0.90×）、prefill L=512 47.1 → 48.7（0.97×）、prefill L=2048 81.3 → 79.8（1.02×）、
峰值显存不变（master bf16 权重仍保留）。也就是说**模型级目前是打平**：整块耗时被
KDA 核与 launch 开销主导，int8 只省 FFN 那一小块；要真正变现得先做
`decode 图` / KDA 核这类大头（见 [decode_graph](../utils/decode_graph.md)）。

## 什么时候用

| 场景 | 建议 |
| --- | --- |
| 单层 FFN 微基准（大 `M`） | 用，`frozen` 路径 1.5–2.3×；MoE 专家需要每个专家 ≥1024 行才回本 |
| 逐 token decode（`M=1`） | 不用，量化开销大于收益（专家路径慢 4–8×） |
| 训练（QAT） | 可以开，前向略快、显存只省激活；别指望省参数 |
| 部署 | 用，权重 4× 更小，`export_int8_weight` + fused kernel |
| 8 GB 单卡省显存 | 优先看 [MoE Training Memory](moe_memory.md)（EP / 缩小 h / recompute），int8 排在后面 |
| 整模型端到端 | 目前 ~打平（KDA 核主导）；等其它大头优化完再看是否翻正 |
