# Kimi Delta Attention / Gated DeltaNet 链路

线性注意力的两个 delta-rule 变体，算子层实现在 `codon/ops/attn_cuda/`，层实现在
`codon/block/attention/`：

| 层 | 算子 | 衰减 |
| --- | --- | --- |
| `GatedDeltaAttention` | `recurrent_gated_delta_rule` / `chunk_gated_delta_rule` | 每头标量 `α_t ∈ R` |
| `KimiDeltaAttention` | `recurrent_kimi_delta_rule` / `chunk_kimi_delta_rule` | 每通道对角 `α_t ∈ R^{Dk}` |

两者递推形式相同（KDA 是 GDN 把标量替换成对角，论文 arXiv:2510.26692）：

```
S_t = (I - β_t k_t k_tᵀ) Diag(α_t) S_{t-1} + β_t k_t v_tᵀ
o_t = q_tᵀ S_t
```

## 什么时候用哪个

| 场景 | 用哪个 | 说明 |
| --- | --- | --- |
| 训练 / prefill（`L` 大） | `chunk_*` | 块内矩阵化 + 跨块并行 scan |
| 逐 token decode（`L = 1`） | `recurrent_*` | 无块划分开销，block 已自动分派 |

分派在 `GatedDeltaAttention.forward` / `KimiDeltaAttention.forward` 里按 `L == 1` 判断，
外部无需关心。

## 这一轮做了哪些优化

旧实现的两个热点都在「kernel launch 次数」，不在 FLOPs：本机（RTX 5070 Laptop,
Windows/WDDM）单次 launch ≈ **320 us**，所以任何「逐 chunk / 逐列」的 python
循环都会把算子拖慢一个数量级。

1. **块内 C×C 核按 2 的幂二分，全程 matmul**：GDN 的 `decay_mask` 是 `[B,H,N,C,C]`
   （标量衰减），直接广播；KDA 是逐通道的，整块算要铺 `[B,H,N,C,C,Dk]`（逐元素、
   纯带宽，实测这一项单独就占 KDA `L=2048` 的 6.1 ms）。现在的做法：
   对下三角的任意元素 `(c, j), c > j`，令 `s = 2^k` 是 `c`、`j` 第一个不同的二进制位，
   则 `c` 落在某个 `2s` 对齐块的**下半**、`j` 落在**上半**；取参考点
   `r = γ[列块末行]`，把 `exp(γ_c - γ_j)` 拆成 `exp(γ_c - r)·exp(r - γ_j)`。
   γ 沿 token 单调不增 ⇒ `γ_c ≤ r ≤ γ_j`，**两个因子都 ≤ 1**，不需要 clamp、
   不会溢出；`s = 1, 2, 4, ..., C/2` 恰好覆盖下三角每个元素一次，每个 `s` 是一次
   batched matmul（`[s,Dk] @ [Dk,s]`），对角项 `q_c·k_c` 单独补。`C=128` 时总共
   ~7 次 matmul 取代了原来几十次逐元素大核。
2. **WY 一次三角求解**：把 `β⊙ǩ` 与 `β⊙v` 沿通道拼成一个右端项，一次
   `solve_unit_lower` 同时解出 `W` 和 `U`（原先是两次求解）。
3. **跨块递推改并行前缀 scan**：`S_{i+1} = A_tilde_i S_i + B_tilde_i` 用
   Hillis-Steele scan（`linear_recurrence_scan`，log2(N) 轮批量 matmul）替代
   N 次 python 循环 —— 这是旧版最大的开销（KDA `L=2048` 时这一圈 70 ms）。
4. **bf16 直通**：`solve_unit_lower` 内部升 fp32（CUDA 的 `triangular_solve_cuda`
   不支持 bf16），入口统一 `.float()`、出口回落原 dtype。现在 KDA/GDN 的 chunk 路径
   可以直接吃 bf16 输入，不再需要调用方手动 float 化。
5. **`chunk_size` 自动档**：`chunk_size=None`（默认）按序列长度选 —— `L ≤ 768` 用 64、
   `L ≥ 3072` 用 256、其余 128。短序列是 launch 受限（再小也压不下去），长序列是
   块数受限（块越大 scan 越少），实测自动档在各长度都落在最优点附近。

公共底片在 `codon/ops/attn_cuda/linalg.py`：

```python
from codon.ops.attn_cuda import linear_recurrence_scan, solve_unit_lower

# (I + N)^{-1} R，N 严格下三角；bf16/fp16 输入也接受
X = solve_unit_lower(L, R)

# S_{i+1} = A_i S_i + B_i  ->  P[i] = S_i, S_final
P, S_final = linear_recurrence_scan(A, B, S0)
```

`chunk_gated_delta_rule_triton` 现在是 `chunk_gated_delta_rule` 的同义词，保留仅为兼容
既有 import：原 Triton kernel 跨迭代 `tl.dot` 会被降为 tf32（精度退化），而纯 torch 的
并行 scan 已经把 kernel 数压到很少，没有必要再维护两套。

## 实测

块内核（`B=1, H=8, Dk=Dv=128`, fp32, min-of-20 × 3 轮）：

| 形状 | 旧（分段 + 整块逐元素） | 二分 matmul（自动 C） |
| --- | --- | --- |
| `L=512` | 6.35 ms | **2.66 ms**（C=64） |
| `L=1024` | — | **2.86 ms**（C=128） |
| `L=2048` | 26.40 ms | **4.84 ms**（C=128） |
| `L=4096` | — | **10.03 ms**（C=256） |

`chunk_size` 扫描（同一形状，fp32）：

| L | C=32 | C=64 | C=128 | C=256 |
| --- | --- | --- | --- | --- |
| 512 | 2.74 | **2.66** | 2.84 | 3.06 |
| 1024 | 5.85 | 3.03 | **2.86** | 3.19 |
| 2048 | 14.51 | 7.31 | **4.84** | 4.78 |
| 4096 | 36.29 | 18.51 | 11.31 | **10.03** |

bf16 输入同时测了：`L=512` 2.84、`L=1024` 2.93、`L=2048` 5.00、`L=4096` 9.83 ms，
与 fp32 同量级（三角求解内部本就是 fp32，其余算术在 bf16 下省一半带宽）。

端到端（`dev/scratch_layer_latency.py`，`BasicBlock` 的一个 KDA 子层，bf16, `B=1`）：

| | 分段版 | 二分 matmul + 自动 C |
| --- | --- | --- |
| `L=512` KDA 算子 / 子层 / 整块 | 4.67 / 8.1 / 28.0 ms | **2.59 / 7.06 / 23.77 ms** |
| `L=1024` KDA 算子 / 子层 / 整块 | — | **3.09 / 7.25 / 25.29 ms** |
| `L=2048` KDA 算子 / 子层 / 整块 | 12.79 / 21.0 / 69.0 ms | **5.13 / 12.89 / 44.34 ms** |
| `L=2048` 峰值显存 | 803 MB | **690 MB** |

- 相对最初的「逐列循环」版本，`L=2048` 的 KDA 算子是 26.34 → **5.13 ms（5.1×）**，
  整块 111.6 → **44.34 ms（2.5×）**。
- 对照 GDN（同一套底片，标量衰减可直接广播）：`L=2048` 3.1 ms，`L=512` 1.5 ms。
  KDA 仍贵一些，多出来的是逐通道核的多层 matmul 与更大的中间张量。
- 剩余成本：`L=2048` 时核约占 KDA 子层的 40%，跨块 scan 与 solve 各占几个百分点，
  其余是投影/norm/conv/输出门。算子仍距 roofline 有距离：二分到 `s=1/2` 的层
  matmul 形状很小、且每层都要 gather/permute。
- 笔记本 GPU 计时抖动可达 ±30%，上表取多轮最小值；看数量级即可。

## 块内 decay 的 Triton 核（`kda_triton.py`，自动启用）

分析显示 `L=2048` 的算子调用里 elementwise 三组合计占 GPU 时间的 43%，而块内
C×C decay（`attn` / `coll`）正是那部分逐元素 exp/mul/scatter 的大头。现在 CUDA
fp32 路径默认走专用 Triton 核（`_decay_fwd_kernel` / `_decay_bwd_kernel`）：

- 前向：按 16×16 tile 分块，非对角 tile 用一个参考点做两次 `tl.dot` 同时算出
  `attn`、`coll`；对角 tile 在核内做二分（与 torch 版同一公式），一次 launch
  产出两个 C×C 矩阵；
- 反向：自定义 autograd Function 一次 launch 用 `tl.atomic_add` 累加 `dq/dk/dg`。
  `tl.dot` 用 `input_precision='ieee'` 以匹配 torch 的 fp32 精度；
- 自动分派 `backend="auto"`：仅「CUDA + fp32 + 未被 `torch.compile`/export 追踪 +
  Dk ≤ 256 + 已安装 Triton」时启用；`backend="torch"` 强制走原二分实现，
  `backend="triton"` 强制启用（不满足条件抛 `RuntimeError`）。与 `compile_op` /
  `compile_train` 不叠加：编译追踪期内走 torch 实现，由 inductor 融合。

同进程对比（RTX 5070 Laptop，整算子 `B=1,H=8,Dk=Dv=128`，`chunk_size=auto`，
20 次中位数，torch 二分版 vs Triton 版）：

| 形状（fp32） | 前向 torch → Triton | 前向加速 | fwd+bwd torch → Triton | 训练加速 |
| --- | --- | --- | --- | --- |
| `L=512` | 2.589 → **1.002 ms** | 2.59× | 10.327 → **3.181 ms** | 3.25× |
| `L=1024` | 3.032 → **1.659 ms** | 1.83× | 12.199 → **4.754 ms** | 2.57× |
| `L=2048` | 3.891 → **3.145 ms** | 1.24× | 17.626 → **9.722 ms** | 1.81× |
| `L=4096` | 10.480 → **9.064 ms** | 1.16× | 51.697 → **25.002 ms** | 2.07× |

整层（`KimiDeltaAttention`，hidden=768, heads=6, head_k_dim=128，bf16 autocast，
`B=1`，同进程交替计时）：

| 形状 | fwd torch → Triton | 前向加速 | fwd+bwd torch → Triton | 训练加速 |
| --- | --- | --- | --- | --- |
| `L=512` | 11.927 → **5.469 ms** | 2.18× | 26.947 → **13.345 ms** | 2.02× |
| `L=2048` | 13.632 → **7.856 ms** | 1.74× | 31.967 → **20.554 ms** | 1.56× |

- 长序列前向提速小（`L=4096` 1.16×），因为跨块 `solve_unit_lower` / scan / matmul
  占比上升，Triton 核只覆盖块内 decay；训练态因反向原本要发大量 elementwise
  kernel，降到 1.8–3.2×。
- 数值（`test_attention_kda.py::TestKimiDeltaDecayTriton`）：核级 fp32 前向误差
  ≤ 1.7e-5、梯度 ≤ 8e-6；整算子两端输出/状态 ≤ 1e-5、全部输入梯度 ≤ 1e-5；
  极端逐通道衰减（-50/步）与 tail padding、`Dk=48`、`C=8` 均一致；原子累加
  的反向在浮点求和顺序上与 torch 不同，误差量级约 1e-9–1e-7。

## 可选：`compile_forward`（整层 `torch.compile`）

算子本身已接近「手工融合的上限」，再往下压的瓶颈是 **kernel launch 数**：一次
`L=2048` 的算子调用是 **198 个 kernel**（elementwise 三组共 1.64 ms，占 3.84 ms
GPU 时间的 43%；fp32 GEMM 走的是 cutlass SIMT，不是 tensor core）。所以最划算的
杠杆不是再手工融合，而是让 inductor 把整层前向打成图：

```python
attn = KimiDeltaAttention(hidden_size=768, num_heads=8, head_k_dim=128,
                          expand_v=1.0, bias=False,
                          compile_forward=True,            # 默认 False
                          compile_mode='reduce-overhead')  # 或 'default'
```

只在 `eval()` 且 `past_key_value is None`（prefill）时生效；带 cache 的 decode
保持 eager，那一段请用 [`DecodeGraph`](../utils/decode_graph.md)（13.6×）。

| 形状（整层 bf16，`B=1`） | eager | `compile_forward` | 加速 |
| --- | --- | --- | --- |
| `L=128` | 3.60 ms | **0.44 ms** | 8.2× |
| `L=512` | 4.02 ms | **1.14 ms** | 3.5× |
| `L=2048` | 7.38 ms | **3.90 ms** | 1.89× |
| `L=4096` | 15.04 ms | **8.28 ms** | 1.82× |

（同进程内 eager / compiled 交替计时、各取 20–40 轮中位数；序列越短越受 launch
支配，所以短序列的倍数反而最大。）

- 单独编译算子（不是整层、只前向）收益远小于整层 —— conv / silu / normalize /
  gating 的融合也是大头；训练态（含反向）的算子编译见下一节，那才划算。
- 数值：fp32 整层 compiled vs eager 差 **5.7e-7**；bf16 差 ≤ 7e-3（≈2 ULP，
  cos 0.99998），换输入/换形状都稳定复现，不是陈旧缓冲。
- 成本：每个新输入形状首次调用编译 **~2 s**（inductor cache 命中）/最多
  57 s（`L=4096` 冷启动），之后走 cache。`mode='default'` 不占 CUDA graph
  pool（显存紧张时用它），但消不掉 launch，`L=2048` 实测约慢 15%。

## 训练：`compile_op` / `compile_train`

训练一步里 KDA 子层是最大的单项（`BasicBlock` L=512 fwd+bwd：三个 KDA 子层
≈57% 的时间）。它同样是 **dispatch 受限**：一次算子调用前向+反向会发 **1358 个
kernel launch**（GPU 只忙 3.5 ms，墙钟 9.3 ms），所以让 inductor 打成图收益很大，
而且这条路径与推理的 `compile_forward` 是分开的（那个只在 eval 生效）：

```python
KimiDeltaAttention(hidden_size=768, num_heads=8, head_k_dim=128,
                   compile_op=True,        # 只编译块内核（训练/推理都生效）
                   compile_train=True)     # 或：训练时编译整层（更划算）
```

两个开关的差别与实测（bf16，`B=1`，fwd+bwd 一步）：

| 配置 | 编译单元 | `L=512` | `L=2048` |
| --- | --- | --- | --- |
| eager | — | 15.4 ms | 35.9 ms |
| `compile_op=True` | `chunk_kimi_delta_rule` | 7.1 ms（2.2×） | 17.3 ms（2.1×） |
| `compile_train=True` | 整层 `_forward_eager` | **5.3 ms（2.9×）** | **14.0 ms（2.6×）** |

- 只编译算子也能拿到 2.1×：算子本身 `L=512` fwd+bwd 10.1 → 3.3 ms、`L=1024`
  11.6 → 4.5 ms（`B=1,H=8,D=128`）；整层再多融合 conv / silu / normalize /
  gating，所以更高。
- 整块 `BasicBlock`（183.1M，4 流，含 MoE，fwd+bwd，同进程交替计时）上：
  `compile_train` 是 L=512 **1.49×**、L=2048 **1.40×**；`compile_op` 是
  **1.28×** / **1.33×** —— 因为 MoE 路由与 HC 不吃这块收益（KDA 子层约占
  整块的 40–57%）。整模型（`HyperStack` 2 块 340.9M，L=512，单进程整步）
  369.9 → 246.9 ms；若外层已经 `torch.compile` 整个模型（见
  [`docs/pipeline.md`](../pipeline.md) 的 `compiled=True`），这两个开关的
  收益会被覆盖，不要叠加。
- 两者同时开启时**整层编译优先**（算子会被 inline），实现里 `_chunk_rule()`
  在训练态直接返回 eager 版本，避免嵌套编译。
- 都只在 `past_key_value is None` 时生效；带 cache 的 decode 走 eager，用
  [`DecodeGraph`](../utils/decode_graph.md)。
- 每个新序列长度会单独编译一次（`dynamic=False`）；执行期失败会自动回退 eager
  并把开关置回 `False`，不会因为编译问题把训练搞崩。
- 数值：`compile_op` 的 fp32 前向/梯度误差 ≤ 1e-4（`test_compiled_op_matches_eager`）；
  bf16 层输出 cos ≥ 0.999。MoE 路由的 argmax 会因浮点噪声翻转，整块的梯度
  逐参数相对差可能到 1e-1 量级，这是路由噪声不是编译错，测试里要按 KDA 子层
  单独对拍。

同轮实测**不划算**的两条（供参考，不要重做）：

- 核内部把元素运算降到 bf16：`L=512` 0.81×、`L=2048` 1.09×、`L=4096` 1.24×，
  且误差 7–9e-3 —— 矩阵太小用不上 tensor core，多出来的是 cast kernel。
- q/k/v 合成一次 GEMM：整层里三条投影合计只占 3%，天花板太低。
- `torch.backends.cuda.matmul.allow_tf32 = True` 只给 1.10×（rel 5.3e-4），
  默认不开。

## 数值等价性

`test/test_attention_kda.py`：

- chunk vs recurrent：`fp32` 下 `max|Δo|` 与 `max|ΔS|` 均 ≤ 1e-6（涵盖
  `chunk_size=8/16/32/64/128`、`L` 非整数倍、带初始状态 `S0`、自动档
  `L=1/2/37/130/256/512/769/1300/3073`）；
- 极端逐通道衰减（一半通道每步 -50、一半 0）：`≤ 8.4e-7`、无 inf/nan；
- 逐参数梯度对拍（q/k/v/beta/g）≤ 6e-6；
- `bf16` 输入：输出 dtype 回落 bf16，误差量级为 bf16 舍入（~3e-3）；
- KDA 在「各通道衰减相同」时与 `chunk_gated_delta_rule` 一致。

三条实现前提（写在 `kda.py` docstring 里）：

1. **q/k 必须先 L2 归一化**（block 层已做 `F.normalize`）。WY 前向替换的良态性依赖
   `|k_c·k_j| ≤ 1`，未归一化时矩阵会病态，与 GDN 同性质。
2. **二分参考点不是近似，也不需要 clamp**：`g = log α ≤ 0`，γ 沿 token 单调不增，
   所以每个「下半 × 上半」块对的两个因子都天然 ≤ 1。KDA 的 `exp(γ_c-γ_j)` 若整块
   拆成 `exp(γ_c)·exp(-γ_j)` 相乘则必然 inf —— 这就是必须按块对取参考点的原因。
3. **`tile_size` 已废弃**：二分方案不需要 tile，参数保留只为兼容旧调用（传入会被忽略）。

## 相关文档

- [Attention](attention.md) —— MHA / GQA / KEV / Fourier
- [INT8 Quantization](../qat/int8.md) —— `Int8Linear` 与 QAT（其中「KDA 只支持 fp32」一条已过时：
  现在 chunk 路径接受 bf16 输入）
