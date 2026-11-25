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
    hidden_features: Optional[int] = None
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

**Fine-grained experts.** When many small experts are used (e.g. `num_experts=64`),
per-expert GEMMs have tiny `M` and the loop is the bottleneck: use
`codon/exp/block/moe.py::ParallelMoE` (`ParallelMoE.from_moe(moe)`), which packs tokens
into `[E, capacity, dim]` and runs batched GEMMs — measured **10× faster** at
`E=64, hidden=256` (13.1 → 3.8 ms at 2048 tokens, 14.5 → 1.2 ms at 512). At `E=8` it is
*not* faster than the loop above (3.30 vs 3.05 ms at 2048 tokens), so the default stays
with `MoE`; see [moe_memory.md](moe_memory.md) for its memory knobs.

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