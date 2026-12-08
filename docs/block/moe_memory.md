# 细粒度 MoE 训练显存研究（以 64 专家为例）

> 面向 `codon/block/moe.py` 与 `codon/exp/block/moe.py` 的训练侧分析：64 专家到底省不省显存、省在哪、以及在本仓怎么落地。
> 口径：bf16 前向/反向 + fp32 优化器（AdamW），不含推理 KV cache。

## 1. 结论先行

**64 专家本身不省显存。** 保持总参数不变时，专家 FFN 的激活总量约等于 `T · top_k · (d + 3h)`（`T = B·L`，`h` 为单个专家的中间维），只取决于「每个 token 实际激活了多少参数」，与专家个数 `E` 无关。`E` 只改变这份激活的「切分方式」。

细粒度真正带来三件事：

1. **同总参数、同激活参数下 loss 更低**（DeepSeekMoE）：把每个专家按中间维切成 `m` 份、`top_k` 乘以 `m`，总参数与激活参数都不变，但组合空间从 `C(8,2)=28` 涨到 `C(64,6)=8.26e6`，等价于「达到同等质量所需的总参数/数据更少」。
2. **让 EP 能开到 64**（1 专家/卡）：每卡专家参数与优化器状态 `∝ 1/EP`。这是唯一能把「每层几亿专家参数」塞进单卡的杠杆——8 个粗专家最多只能 `EP=8`。
3. **负载更均衡**：每个专家收到的 token 对数约为 `T·top_k/E`，泊松相对波动 `≈ 1/√(T·top_k/E)`。`T·top_k=49152`、`E=64` 时每个专家约 768 对、波动 ±3.6%，capacity factor 可以从 1.25 压到 1.05，同时每专家 matmul 更小，grouped GEMM 更容易吃满。

所以正确的问题不是「64 专家怎么省显存」，而是：
**「在 EP=8/16/32、每专家 1/4 大、recompute 打开、无 padding 的 grouped GEMM 下，64 专家能不能塞进单卡」**——能，且通常比「8 个粗专家 + 单卡硬扛」更省。

## 2. 显存账本

### 2.1 参数侧（训练稳态）

| 项 | bf16 参数 | 显存 |
|---|---|---|
| 权重 | 2 P | 2 B/param |
| 梯度 | 2 P | 2 B/param |
| fp32 master weight | 4 P | 4 B/param |
| Adam m / v | 4 P + 4 P | 8 B/param |
| **合计** | | **16 B/param**（bf16 优化器状态可降到 12 B/param） |

分片规则：

- 分布式优化器 / ZeRO-1/2：参数与优化器状态 `/ N_dp`；
- FSDP / ZeRO-3：`/ N`（含权重）；
- **EP**：专家部分的权重与优化器状态 `/ EP`（注意力部分不变）；
- TP：三项都 `/ TP`，但 MoE 层通信代价高，Megatron 的建议是**专家层优先 EP 而不是 TP**（`expert-tensor-parallel-size=1`）。

### 2.2 激活侧（每层，`T = B·L` 个 token）

| 项 | 大小（元素数） | 说明 |
|---|---|---|
| 路由 logits | `T · E` | 建议 fp32，`E=64` 时相对 `T·d` 很小 |
| top-k 索引/权重 | `T · top_k` | 整型/浮点 |
| permute 后的 token | `T · top_k · d` | 每个 token 被复制 `top_k` 份，MegaBlocks/Megatron 的 permute fusion 就是消这个 |
| 专家 FFN 中间激活 | `T · top_k · (d + 2h + h)` | SwiGLU：专家输入、gate、up、乘积、输出 |
| capacity padding | `E · capacity − T · top_k` 行 | `capacity = ceil(cf · T·top_k/E)`，`cf=1.25` 时约 25% 浪费 |
| EP all-to-all 缓冲 | `(T·top_k/EP) · d` 的 send + recv | 通信/计算重叠时可能翻倍 |

**关键观察**：专家激活项 `T·top_k·(d+3h)` 里没有 `E`。`E` 只影响 padding 项的「块对齐浪费」（`∝ E × block_size`，见 MegaBlocks 的 block-sparse 方案）和负载均衡。

### 2.3 算例（`d=768`、`B·L=8192`、`E=64`、`top_k=6`、20 层、SwiGLU）

| | 粗专家 `h=2048`（=4d） | 细专家 `h=512`（=d） |
|---|---|---|
| 每专家参数 | `3·768·2048 ≈ 4.72M` | `3·768·512 ≈ 1.18M` |
| 每层专家参数 | 302M | 75.5M |
| 20 层参数显存（16 B/param） | 96.6 GB | 24.2 GB |
| 每层专家激活（`T·top_k=49152` 对 × `(d+3h)`） | ≈ 680 MB | ≈ 226 MB |
| 20 层激活（不 recompute） | ≈ 13.6 GB | ≈ 4.5 GB |
| grouped 专家缓冲（dropless `E·cap·2h`，bf16，`cap≈T·top_k/E=768`） | ≈ 100 MB/层 | 同左 |

结论：**`h` 才是参数显存的主项**；`E` 只决定要不要 EP。把 8 专家直接扩到 64 而不缩 `h`，参数 ×8（96.6 GB / 20 层），单卡必然 OOM——这不是「细粒度省显存」，而是「参数变多」。

## 3. 手段与代价（按收益排序）

| # | 手段 | 省哪本账 | 量级 | 代价 |
|---|---|---|---|---|
| 1 | **EP**（专家并行） | 专家权重+优化器 | `1/EP` | all-to-all；Megatron 实测未优化时占训练时间 30–40% |
| 2 | 分布式优化器 / FSDP | 权重+优化器 | `1/N_dp` | reduce-scatter/all-gather |
| 3 | 缩小 `h`（细粒度分段） | 专家参数+激活 | 与 `h` 成正比 | 每专家表达力下降，需更大 `top_k` 补偿 |
| 4 | dropless + grouped GEMM + permute fusion | 激活 | padding −20~25%，省掉 2–3 份 `T·top_k·d` 临时；本机实测吞吐 1.5–10× | 需要排序/分桶实现；瞬态 `[E,cap,2h]` 抬高峰值 0.2–0.6 GB |
| 5 | recompute（`moe_act` / `expert_fc1`） | 激活 | 论文口径专家激活 −60~70%；本机只 checkpoint 专家块时峰值 −31%（`T=8192,h=2048`） | +0.6–1.6× 时间 |
| 6 | FP8（blockwise e4m3） | 激活 + 权重 + 通信 | 各 −50% | Hopper+ 与 TE；router 保持 fp32 |
| 7 | activation offload | 激活 | 按 offload 模块占比 | PCIe 带宽 |
| 8 | 负载均衡（aux-loss-free bias / quantile） | capacity 浪费 | `cf` 1.25→1.05，省 ~20% padding | 需要按专家计数的 bias 更新 |

补充的小动作：

- `torch.where(topk_indices == i)` 是 `E` 次 `T×E` 布尔扫描（`codon/block/moe.py` 当前实现），`E=64` 时是 64 次；改成一次 `argsort` + 用 `bincount`/`cumsum` 求每专家段的 offset。
- 不要构造 `T×E` 的 dense one-hot 做 aux loss，用 `scatter_`/`index_add_`。
- router logits 保持 fp32（Megatron：高专家数时 fp32 路由精度明显影响收敛）。

## 4. 64 专家的三个具体陷阱

1. **参数爆炸**：`E: 8 → 64` 而 `h` 不变 ⇒ 每层专家参数 `4.7M → 302M`。要么 `h/4`（DeepSeekMoE 做法），要么接受 8× 参数并靠 EP/PP 分摊。
2. **激活碎片化**：逐专家 Python 循环（本仓 `MoE.forward`）会生成 64 套生命周期不同的中间张量，且 `E` 次 kernel 启动 + `E` 次 `torch.where` 全表扫描，agent 小时被启动开销拖死。`codon/exp/block/moe.py::ParallelMoE` 已改成 dropless grouped（`argsort` 打包 → 单次 `torch.bmm` → `index_add_` 回散），实测小 batch 快 3–10×，但代价是持有整块 `[E, cap, 2h]` 瞬态激活，峰值显存比循环高 0.2–0.6 GB（§6）。
3. **切分粒度是「层」不是「专家」**：`ParallelExpert` 把 `weight1` / `weight2` 存成单个大 `Parameter`，`ZeRO-3`/EP 只能按这个参数整体切，做不到「每卡一个专家」。要走 EP，参数必须按专家拆成 `nn.ParameterList`（或 `[E]` 维再 view）。

## 5. 本仓落地路线

### Step 1（已完成）：dropless grouped 专家路径

`codon/exp/block/moe.py::ParallelMoE` 已重写为 dropless 实现：路由只算一次 → `argsort(indices, stable=True)` 把 `(token, choice)` 对按专家排序 → `bincount`/`cumsum` 求每个专家的起点 → 打包进 `[E, cap, d]`（`cap` = 本 batch 单专家最大 token 对数，不乘容量因子）→ 一次 `torch.bmm` 批处理所有专家 → `index_add_` 回散。不丢 token、无 1.25 倍 padding。

- 接口：`ParallelMoE.from_moe(moe)` 从已有 `MoE` 逐位等价迁移权重（普通专家拷 `fc1`/`fc2`，门控专家把 `gate_proj`/`up_proj` 拼成一块），`test/test_moe_parallel.py` 13 项覆盖：前向等价（<1e-6）、`aux_loss` 等价、`chunk_size` 等价、`capacity_factor` 丢弃、极端路由、bf16、参数计数与 `hidden_features` 覆盖。
- 旋钮：`hidden_features`（细粒度小专家）、`capacity_factor=None`（dropless）/`1.0~1.25`（定长+丢弃）、`chunk_size`（分块专家计算，路由仍只算一次）、`recompute`（`torch.utils.checkpoint` 包住专家计算）、`bias`、`dropout`。
- `codon/block/moe.py::MoE` 新增 `hidden_features`（默认 `model_dim*4`，向后兼容），用于构造 DeepSeekMoE 式的「专家数 ×m、每专家中间维 /m、top_k ×m」对照。

### Step 2（单卡显存）

见 §6 的实测清单。要点：先定 `h`（参数主项），再用 grouped 换吞吐，最后用 `chunk_size + recompute` 或梯度累计换激活。

### Step 3（多卡）

- EP：专家按 rank 分片 + all-to-all dispatch/combine（`dispatch → 本地专家 → combine`），可与 DP/PP 组合；现有 `ParallelExpert` 把权重存成 `[E, ...]` 单参数，做 EP 需要按专家视图切分（或用分片加载）；
- 分布式优化器（ZeRO-1 等价物）先把优化器状态从单卡拿走；
- 有 Hopper 时可上 FP8（weights/activations）。

## 6. 单卡 8 GB 实测（RTX 5070 Laptop，bf16）

环境：`NVIDIA GeForce RTX 5070 Laptop GPU`（8151 MiB）、`torch 2.13.0+cu132`、`sm_120`。所有数字来自真实模块（`MoE` vs `ParallelMoE.from_moe`），`d=512, E=64, top_k=4`，`F.mse_loss(...).backward()` + `zero_grad(set_to_none=True)`，2 次预热后 6 次迭代取最优。

| 配置 | 参数 | 峰值显存 loop / grouped | loop | grouped | 提速 |
| --- | --- | --- | --- | --- | --- |
| `h=2048, T=1024` | 134.4M | 0.57 / 0.60 GB | 86.5 ms | 8.7 ms | 10.0× |
| `h=2048, T=8192` | 134.4M | 0.81 / 1.38 GB | 66.2 ms | 45.2 ms | 1.5× |
| `h=512, T=16384` | 33.7M | 0.63 / 0.94 GB | 89.2 ms | 28.8 ms | 3.1× |

- **小 batch 上 loop 是被 kernel 启动数拖死的**：64 个专家各自一次小 GEMM + 一次 `torch.where` 全表扫描，`T=1024` 时 grouped 快近 10×；`T` 变大后两者都进入 compute-bound，差距收敛到 1.5–3×。
- **grouped 的代价是峰值显存**：它要持有整块 `[E, cap, 2h]` 的中间激活。`h=2048, T=8192` 时比 loop 多 0.57 GB（1.38 vs 0.81）。
- **`chunk_size + recompute` 是显存旋钮**：同配置 1.38 → 0.95 GB（−31%），代价 45 → 107 ms；`h=512, T=16384` 时 0.94 → 0.64 GB（回到 loop 水平）。
- **优化器状态实测**（20M 参数）：`AdamW(foreach=True)` 13.4 B/param、`AdamW(foreach=False)` 15.4、`SGD(momentum=0.9)` 9.4。8 GB 卡扣掉 CUDA context + cuBLAS workspace（约 0.6–1.2 GB）后，AdamW 下参数上限约 450M，但要留激活，实际舒适区 **150–250M**。
- ⚠️ 这台笔记本卡同一变体两次跑能差 ±30%（46 / 65 ms），显存读数受 cuBLAS workspace 选择影响也有 ±0.5 GB 抖动；上表结论只看量级与排序，不要当精度基准。

**按优先级排的操作清单（单卡 8 GB）**

1. 先算参数账：专家参数 ≈ `E · 2 · d · h`（SwiGLU 是 `3·d·h`），乘 14 B/param。`E=64, d=768` 时 `h=512` → 50M，`h=1024` → 100M，`h=2048` → 200M（≈2.7 GB 状态）。
2. 规模不够就「提 E、降 h」：`E=64, top_k=6, h=d/2` 与 `E=8, top_k=1, h=2d` 参数/激活相当，但更细粒度、更均衡（每专家负载波动 ≈ `1/√(T·top_k/E)`）。
3. 换 `ParallelMoE.from_moe(moe)` 拿吞吐（小 batch 2–10×，大 batch 1.5–3×）。
4. 显存吃紧再上 `chunk_size=1024, recompute=True`（−30% 峰值，+0.6–1.6× 时间），或干脆减 micro-batch 用梯度累计。
5. 优化器：优先 `AdamW(foreach=True)`；极限情况下 `SGD(momentum)` 或 8-bit/Adafactor。
6. 可选：`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 减少碎片；测量一律看 `torch.cuda.max_memory_allocated()`，不要看 `nvidia-smi`。

## 7. 参考

- DeepSeekMoE: *Towards Ultimate Expert Specialization in MoE Language Models* — [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)（细粒度分段、共享专家、保持总参数与激活参数不变）
- Megatron Core MoE 文档 / README — [docs.nvidia.com/megatron-core](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/api-guide/moe.html)（EP/TP/PP 的显存分摊表、dropless、`--moe-grouped-gemm`、`--moe-permute-fusion`、`moe_act/expert_fc1` recompute、fine-grained activation offloading、aux-loss-free）
- *MegaBlocks: Efficient Sparse Training with Mixture-of-Experts* — [arXiv:2211.15841](https://arxiv.org/abs/2211.15841)（block-sparse，不丢 token、不 padding，端到端比 Tutel 快 ~40%）
- DeepSeek-V3 Technical Report — [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)（256 routed experts / top-8 / 671B total / 37B active、blockwise FP8、aux-loss-free、routed experts 部署在 8 节点 64 卡上）
- *MoE Parallel Folding* — [arXiv:2504.14960](https://arxiv.org/abs/2504.14960)（注意力与 MoE 层用不同并行映射，避免为注意力付 EP 的代价）
