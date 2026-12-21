# MoE Module Documentation

## Overview

The MoE (Mixture of Experts) module provides implementations of Mixture-of-Experts architectures, supporting shared experts and auxiliary loss for load balancing.

## Data Classes

### MoEOutput

Output of the Mixture-of-Experts model.

```python
@dataclass
class MoEOutput:
    output: torch.Tensor
    aux_loss: Union[torch.Tensor, None]
```

### MoEInfo

Parameter counts for the MoE model.

```python
@dataclass
class MoEInfo:
    total_count: int
    active_count: int
```

---

## Classes

### Expert

A single expert module in the Mixture-of-Experts architecture. Wraps the MLP module.

#### Constructor

```python
Expert(
    in_features: int,
    hidden_features: int,
    out_features: int,
    use_gate: bool = False,
    dropout: float = 0.1
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| in_features | int | - | Number of input features |
| hidden_features | int | - | Number of hidden features |
| out_features | int | - | Number of output features |
| use_gate | bool | False | Whether to use Gated MLP |
| dropout | float | 0.1 | Dropout probability |

**Example Usage:**

```python
import torch
from codon.block import Expert

expert = Expert(
    in_features=768,
    hidden_features=3072,
    out_features=768,
    use_gate=True
)

x = torch.randn(128, 768)
output = expert(x)
print(f"Output shape: {output.shape}")  # [128, 768]
```

---

### MoE

Mixture-of-Experts module with support for shared experts and auxiliary loss.

#### Constructor

```python
MoE(
    model_dim: int,
    top_k: int,
    num_experts: int,
    num_shared_experts: int = 0,
    use_aux_loss: bool = False,
    use_gate: bool = False,
    hidden_features: Optional[int] = None,
    grouped_gemm: bool = True,
    grouped_max_tokens: int = 1024,
    grouped_train: bool = True,
    grouped_train_max_tokens: int = 1024,
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | Model dimension |
| top_k | int | - | Number of experts to route to per token |
| num_experts | int | - | Total number of experts |
| num_shared_experts | int | 0 | Number of shared experts |
| use_aux_loss | bool | False | Whether to use auxiliary loss for load balancing |
| use_gate | bool | False | Whether to use Gated MLP for experts |
| hidden_features | int | `model_dim * 4` | Intermediate dim per expert (fine-grained MoE shrinks it) |
| grouped_gemm | bool | True | 推理时允许 `torch._grouped_mm` 快路径（见下文性能一节） |
| grouped_max_tokens | int | 1024 | 推理快路径的 token 上限；超过则走逐专家循环 |
| grouped_train | bool | True | 训练态也走 grouped（`_grouped_mm` 自带 autograd），rows 上限见下一项 |
| grouped_train_max_tokens | int | 1024 | 训练快路径的 rows 上限；rows≥2048 时逐专家循环更划算（堆叠权重开销已由持久共享存储消除） |
| chunk_size | int | None | 路由专家按 `chunk_size` 个 token 分块计算（路由只算一次），限制专家 FFN 激活峰值；推理/训练都生效 |
| recompute | bool | False | 训练时对每个 chunk 的专家计算做 activation checkpoint，反向重算前向换激活显存（仅训练且 grad 打开时生效） |

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| experts | nn.ModuleList | List of expert modules |
| shared_experts | nn.ModuleList | List of shared expert modules |
| gate | nn.Linear | Gating network to route tokens to experts |
| use_gate | bool | Whether experts use gating mechanism |

#### Methods

**count_params()** - Count parameters with support for active parameter counting:

```python
def count_params(
    self,
    trainable_only: bool = False,
    active_only: bool = False,
    human_readable: bool = False,
    seen: set = None
) -> Union[int, str]
```

**info** - Property to get parameter count information:

```python
@property
def info(self) -> MoEInfo
```

#### forward()

```python
def forward(self, x: torch.Tensor) -> MoEOutput
```

**Input shape:** `[Batch, Seq, Dim]`

**Output:** `MoEOutput` containing:
- `output`: Output tensor with shape `[Batch, Seq, Dim]`
- `aux_loss`: Auxiliary loss (if enabled)

#### Example Usage

```python
import torch
from codon.block import MoE

moe = MoE(
    model_dim=768,
    top_k=2,
    num_experts=8,
    num_shared_experts=1,
    use_aux_loss=True,
    use_gate=True
)

x = torch.randn(2, 64, 768)
output = moe(x)
print(f"Output shape: {output.output.shape}")  # [2, 64, 768]
print(f"Aux loss: {output.aux_loss}")
```

---

## Routing implementation (performance)

`MoE.forward` routes with **sorted bucketing** instead of the classic per-expert
`torch.where` lookup:

1. flatten `topk_indices` to `[T*K]` and `argsort(stable=True)` it, so every expert's
   tokens become one contiguous slice;
2. gather inputs once (`x_flat[pair_token]`) and run each expert on its slice;
3. apply the routing weights and scatter back with a **single** `index_add_`.

This removes `num_experts` × (`torch.where` + `nonzero` + per-expert `index_add_`);
`nonzero` in particular forces a device→host sync per expert per layer.

For gated experts (`gate_proj` + `up_proj` + `down_proj`) the two input projections are
concatenated and executed as one GEMM (`MoE._expert_forward`): same FLOPs, one kernel
fewer, and a 2× wider `N` which tensor cores like. Shared experts use the same path.

Measured on `model_dim=768, hidden=2048, num_experts=8, top_k=2` + 1 shared expert,
bf16, RTX 5070 Laptop (min-of-10):

| tokens | routing loop | sorted bucketing | speedup | CUDA kernels (T=2048) |
| --- | --- | --- | --- | --- |
| 1 | 1.17 ms | **0.98 ms** | 1.22× | — |
| 64 | 2.41 ms | **1.76 ms** | 1.37× | — |
| 512 | 3.10 ms | **1.86 ms** | 1.67× | — |
| 2048 | 3.39 ms | **3.05 ms** | 1.11× | 158 → **107** |

At large token counts the expert GEMMs dominate (≈1.35 ms for the routed part, ≈0.65 ms
for the shared expert), so the win shrinks; at small/medium token counts the routing
overhead is a large share.

**int8 / QAT.** When `gate_proj` and `up_proj` are `Int8Linear` (i.e. `qat='ffn'`),
`_expert_forward` switches to `codon.qat.fused_gate_up`, which computes
both projections with **one** int8 GEMM (activation quantized once, weights concatenated
as `[2N, K]`). This matters for correctness of QAT: the bf16 `torch.cat` path would
silently read the bf16 master weights and skip int8 entirely. The fused path is bitwise
identical to calling the two `Int8Linear` layers separately. Note the crossover:
int8 only pays off above ~4096 rows *per expert*, so decode and short prefills should
stay bf16 — see [INT8 Quantization](../qat/int8.md#moe-专家gate--up-投影融合).

**推理快路径：`torch._grouped_mm`.** 推理（`no_grad`）且 token 数适中时，`MoE` 把
「按专家分组的 GEMM」交给 `torch._grouped_mm`：权重预先堆成 `[E, D, 2H]` / `[E, H, D]`
（按参数的 `id` + `_version` 缓存，`load_state_dict` / `.to()` / QAT 替换后自动失效），
`offs` 用 device 上的 `counts.cumsum(0)`，**没有 `.tolist()` 同步**。实测（同形状，
交替 A/B，min-of-rounds）：

| 每层 MoE tokens | 逐专家循环 | grouped | 加速 |
| --- | --- | --- | --- |
| 256 | 2.80 ms | **1.54 ms** | 1.81× |
| 512 | 2.75 ms | **1.55 ms** | 1.78× |
| 1024 | 2.75 ms | **2.06 ms** | 1.33× |
| ≥2048 | 不使用（超过 `grouped_max_tokens`） | | |

整块（3 KDA + 1 GQA，4 条残差流）的 prefill 上只有 **1.10–1.14×**（L=128–1024）：
MoE 约占 block 的 1/4，其余被 KDA 核主导。

**训练路径同样能用（`grouped_train`）。** 专家权重以**持久共享存储**实现：构造时把每个门的
`gate_proj/up_proj/down_proj`（及 bias）塞进同一份 `[E, 2H, D]` / `[E, D, H]` 存储，
每个专家的 leaf parameter 只是该存储上的视图（不复制、`parameters()` 不重复计数）。
`_expert_weight_stacks(keep_graph=True)` 每步不再 `cat`/`stack` 重建权重，而是经
`_StackedExpertViews`（autograd.Function）把存储转置视图交给 `torch._grouped_mm`，
backward 按 `(output, expert, slice)` 把梯度切回对应的 leaf parameter，普通优化器直接原地
更新这份共享存储。推理路径（`keep_graph=False`）同样零拷贝返回视图，权重原地更新自动可见。
`.to()`/`.cuda()` 会在 `MoE._apply` 中自动重建共享存储（copy 一次）；QAT/LoRA 替换掉普通
`nn.Linear` 后 `_expert_weight_stacks` 返回 `None` 并释放旧存储。fwd+bwd 实测（`dim=768,
E=8, hidden=2048`，42.5M，bf16，median-of-100，含 autograd Function 开销）：

| rows | 逐专家循环 | grouped | 加速 |
| --- | --- | --- | --- |
| 256 | 12.29 ms | **10.03 ms** | 1.23× |
| 512 | 13.46 ms | **11.92 ms** | 1.13× |
| 1024 | 11.92 ms | 12.62 ms | 0.94× |
| 2048 | 18.59 ms | 20.47 ms | 0.91× |
| 4096 | 24.67 ms | 29.59 ms | 0.83× |

整块 fwd+bwd（183.1M）：L=128（512 rows）131.2 → **104.6 ms（1.25×）**、L=256
（1024 rows）104.0 → **90.4（1.15×）**、L=512（2048 rows）88.9 → 90.7（0.98×）。
**端到端训练步收益很小**（2 块 340.9M 的 HyperStack + embed/head，含 optimizer）：
L=128 265.5 → 246.1 ms（1.08×）、L=256 194.7 → 193.1（1.01×）、L=512 204.8 → 204.7
（1.02×）——MoE 只占一步的约 1/4，真正的杠杆还是
`BasicBlock(compile_train=True)`。与 `compile_train` 可以共存（没有子层回退，inductor
对 `_grouped_mm` 直接 graph break，实测编译后 L=128 96–98 ms，开/关 grouped 基本一致）。

限制与注意：
- 快路径要求 **`no_grad` 或 `grouped_train=True`**、bf16/fp16、`tokens <= grouped_max_tokens`
  （推理，默认 1024）/ `grouped_train_max_tokens`（训练，默认 1024）、专家全是普通
  `nn.Linear`；fp32、int8 专家、`grouped_train=False` 自动回退循环。
- 上游梯度必须是**真实张量**：`out.sum().backward()` 会产生 stride-0 的 expand 梯度，
  kernel 直接报 `Invalid strides/sizes`；用 `(out * w).sum().backward()` 或任何加权和即可
  （`routed_output` 之后还有 `index_add_`，实际模型里不会碰到）。
- 堆叠权重每步重建开销已被持久共享存储消除（`_expert_weight_stacks` 每次约 0.0 ms）；
  阈值仍定在 1024，因为 rows≥2048 时逐专家循环本身的 `M` 已足够大，grouped 反而更慢。

**显存旋钮 `chunk_size` / `recompute`（主 `MoE` 同样支持）。** 训练时把
`chunk_size` 与 `recompute=True` 配对使用：分块让每个 token 块的专家 FFN 激活只在
块内，`recompute` 用 `torch.utils.checkpoint` 换掉保存的中间激活（反向按块重算）。
实测（`d=512, E=4, top_k=2, hidden=2048, bf16, fwd+bwd`，RTX 5070 Laptop 8GB，
`grouped_gemm=False`）：

| 配置 | 峰值显存 | 步时间 |
|------|---------|--------|
| 无分块 / 无重算 | 482 MiB | 20 ms |
| `chunk_size=2048, recompute=True` | 249 MiB（−48%） | 34 ms |
| `chunk_size=1024, recompute=True` | 205 MiB（−57%） | 51 ms |
| `chunk_size=512, recompute=True` | 186 MiB（−61%） | 78 ms |

只开 `chunk_size` 不配 `recompute` 时，autograd 仍保留每块的中间图，训练峰值几乎不降
（`T=2048,d=512,h=1024`：156→154 MiB）；它真正的收益是配合 `recompute`（训练）或在
推理/`no_grad` 下限制峰值。

**Fine-grained experts.** When many small experts are used (e.g. `num_experts=64`),
per-expert GEMMs have tiny `M` and the loop is the bottleneck: use
`codon/block/moe.py::ParallelMoE` (`ParallelMoE.from_moe(moe)`), which packs tokens
into `[E, capacity, dim]` and runs batched GEMMs — measured **10× faster** at
`E=64, hidden=256` (13.1 → 3.8 ms at 2048 tokens, 14.5 → 1.2 ms at 512). At `E=8` it is
*not* faster than the loop above (3.30 vs 3.05 ms at 2048 tokens), so the default stays
with `MoE`; see [moe_memory.md](moe_memory.md) for its memory knobs.

`MoEFFN` / `BasicBlock` 按专家数自动选择实现：`num_experts >= moe_parallel_threshold`
（默认 32）时构造阶段就 `ParallelMoE.from_moe(moe)`，否则保持 `MoE`。`qat != 'none'`
时强制用 `MoE`——`ParallelMoE` 的堆叠参数（`[E, K, N]`）不支持 `Int8Linear` 替换。

**Expert parallelism (EP).** `ParallelMoE.from_moe(moe, ep_group=group)` 可把 routed
experts 连续切分到 `ep_group` 的各 rank 上；`MoEFFN(..., ep_group=group)` 与
`TransformerMoEDecoder(..., ep_group=group)` 也已透传该参数（需要先初始化
`torch.distributed`，例如 `codon.distributed.init_from_env()`）。前向在所有专家上算路由，
再把 token 经 `all_to_all_single` 发到专家所在 rank，本地
`ParallelExpert` 计算后 all-to-all 返回并按原序写回；反向梯度自动随 all-to-all 回到
owner。`gate` 与 shared experts 在各 rank 上复制，专家参数只存在于 owner rank。

约束与注意点：

- `ep_size` 必须 ≤ `num_experts`；专家按连续区间切分，除不尽的余数分给靠前的 rank，
  每个 rank 用 `ep_start` / `num_local_experts` 描述自己的区间；
- `chunk_size` 与 `ep_group` 互斥（同时传入抛 `ValueError`）；`recompute=True` 仍可用于
  EP 的本地专家分块；
- `capacity_factor` 按跨 rank 全局的 token-expert 对数（`all_reduce` 求和）计算容量；
  `aux_loss` 用全局路由分布（`self.num_experts`）计算，与非 EP 一致；
- `ParallelMoE` 的堆叠参数不支持 `Int8Linear`，所以 QAT 下仍要用 `MoE`（EP 包装同样
  受此限制）；`moe_parallel_threshold` 的自动选择与显式 `ep_group` 相互独立；
- 用 `PretrainPipeline` 训练时，`distributed_optimizer=True` 会把 EP 专家梯度乘
  `1/world_size`，与 ZeRO 对复制参数（dense/gate/shared）的平均语义对齐；自行写训练
  循环时需要手动做同样的缩放/平均；
- EP 必须放在 `init_from_env()`（或你自己初始化的 `dist`）之后构建，启动方式见
  `codon/distributed.py` 与 `docs/block/moe_memory.md` 的 Step 3。

**不推荐的优化（已实测否决）。** 把 shared expert 折进同一次 grouped GEMM：T=256 1.80×、
T=512 1.64×、T=1024 1.01×，与不折叠持平或更差（多一次 `torch.cat` 与更大的 GEMM）。
单独去掉 `counts.cumsum(0).tolist()` 的 D2H 同步：3.876 vs 3.797 ms（T=2048），几乎为 0
——GPU 本来就在等路由结果；同步只有在 grouped 路径里「顺带消失」才有意义。

---

## Usage Patterns

### Building a MoE Transformer

```python
import torch.nn as nn
from codon.block import TransformerMoEDecoder

class MoETransformer(nn.Module):
    def __init__(self, model_dim=768, num_layers=12, num_heads=12):
        super().__init__()
        self.decoder = nn.ModuleList([
            TransformerMoEDecoder(
                model_dim=model_dim,
                num_heads=num_heads,
                num_kv_heads=4,
                top_k=2,
                num_experts=8,
                use_aux_loss=True,
                idx=str(i)
            )
            for i in range(num_layers)
        ])
    
    def forward(self, x):
        total_aux_loss = 0
        for layer in self.decoder:
            output = layer(x)
            x = output.output
            if output.aux_loss is not None:
                total_aux_loss += output.aux_loss
        return x, total_aux_loss

model = MoETransformer(model_dim=768, num_layers=12)
x = torch.randn(2, 64, 768)
output, aux_loss = model(x)
print(f"Output shape: {output.shape}")      # [2, 64, 768]
print(f"Total aux loss: {aux_loss}")
```

### Understanding Active vs Total Parameters

```python
moe = MoE(
    model_dim=768,
    top_k=2,
    num_experts=8
)

info = moe.info
print(f"Total parameters: {info.total_count}")
print(f"Active parameters: {info.active_count}")  # Only top_k experts per token
```

### Using Shared Experts

Shared experts are always used by all tokens:

```python
moe = MoE(
    model_dim=768,
    top_k=2,
    num_experts=8,
    num_shared_experts=1  # This expert is always applied
)

x = torch.randn(2, 64, 768)
output = moe(x)
```

---

## Notes

1. **Top-K Routing**: Each token is routed to `top_k` experts based on gating scores.
2. **Auxiliary Loss**: Helps balance expert utilization and prevent some experts from being unused.
3. **Shared Experts**: Always applied to all tokens, useful for shared computations.
4. **Parameter Efficiency**: MoE models have many parameters but only activate a subset per token, making them computationally efficient.
5. **Expert Capacity**: Consider setting appropriate batch sizes to avoid overloading individual experts.
