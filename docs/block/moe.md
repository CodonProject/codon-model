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
| grouped_train_max_tokens | int | 1024 | 训练快路径的 rows 上限；rows≥2048 时重建堆叠权重的开销抵消收益 |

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
`_expert_forward` switches to `codon.block.int8_linear.fused_gate_up`, which computes
both projections with **one** int8 GEMM (activation quantized once, weights concatenated
as `[2N, K]`). This matters for correctness of QAT: the bf16 `torch.cat` path would
silently read the bf16 master weights and skip int8 entirely. The fused path is bitwise
identical to calling the two `Int8Linear` layers separately. Note the crossover:
int8 only pays off above ~4096 rows *per expert*, so decode and short prefills should
stay bf16 — see [INT8 Quantization](int8.md#moe-专家gate--up-投影融合).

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

**训练路径同样能用（`grouped_train`）。** `torch._grouped_mm` **自带 autograd**
（fp32 下与逐专家循环的前向、逐参数梯度逐位一致），所以训练态也能走分组 GEMM：
`_expert_weight_stacks(keep_graph=True)` 在 `torch.enable_grad()` 下现场 `cat`/`stack`
**不写缓存**（每步权重都会变，缓存会指向上一轮的图），并直接返回转置视图
（kernel 接受非连续 B，省掉 `contiguous()` 拷贝）。fwd+bwd 实测（`dim=768, E=8,
hidden=2048`，42.5M，bf16，min-of-10）：

| rows | 逐专家循环 | grouped | 加速 |
| --- | --- | --- | --- |
| 256 | 13.45 ms | **8.46 ms** | 1.59× |
| 512 | 6.10 ms | **5.02 ms** | 1.21× |
| 1024 | 11.57 ms | **8.18 ms** | 1.41× |
| 2048 | 8.57 ms | 8.83 ms | 0.97× |
| 4096 | 13.67 ms | 14.25 ms | 0.96× |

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
- 每步重建堆叠权重约 **1.9–2.1 ms**/层；rows≥2048 时这笔开销吃掉全部收益，所以阈值定在
  1024，别调大。
- 与前向一样，T≥2048 时逐专家 `M` 已经足够大，grouped 反而更慢。

**Fine-grained experts.** When many small experts are used (e.g. `num_experts=64`),
per-expert GEMMs have tiny `M` and the loop is the bottleneck: use
`codon/exp/block/moe.py::ParallelMoE` (`ParallelMoE.from_moe(moe)`), which packs tokens
into `[E, capacity, dim]` and runs batched GEMMs — measured **10× faster** at
`E=64, hidden=256` (13.1 → 3.8 ms at 2048 tokens, 14.5 → 1.2 ms at 512). At `E=8` it is
*not* faster than the loop above (3.30 vs 3.05 ms at 2048 tokens), so the default stays
with `MoE`; see [moe_memory.md](moe_memory.md) for its memory knobs.

`MoEFFN` / `BasicBlock` 按专家数自动选择实现：`num_experts >= moe_parallel_threshold`
（默认 32）时构造阶段就 `ParallelMoE.from_moe(moe)`，否则保持 `MoE`。`qat != 'none'`
时强制用 `MoE`——`ParallelMoE` 的堆叠参数（`[E, K, N]`）不支持 `Int8Linear` 替换。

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