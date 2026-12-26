# Pooling Module Documentation

## Overview

The pooling module provides task-level pooling blocks. Currently it contains
[`AttentiveStatisticsPooling`](#attentivestatisticspooling), the attentive mean/std
pooling used by speaker recognition models such as ECAPA-TDNN.

## Classes

### AttentiveStatisticsPooling

Attentive statistics pooling over the time dimension for 1D sequence features.

```python
class AttentiveStatisticsPooling(BasicModel):
    def __init__(
        self,
        channels: int,
        attention_channels: int = 128,
        global_context: bool = True,
        eps: float = 1e-12,
        dropout: float = 0.0,
    )
    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| channels | int | - | Input channel count `C` of `[B, C, T]` features |
| attention_channels | int | 128 | Hidden channels of the attention network |
| global_context | bool | True | Append global mean/std to each frame's attention input |
| eps | float | 1e-12 | Numerical epsilon for standard deviation |
| dropout | float | 0.0 | Dropout inside the attention TDNN |

The block computes attention weights `alpha[b, :, t]` with a pointwise TDNN
(followed by `tanh` and a `Conv1d`), optionally conditioned on the utterance
mean and standard deviation, and normalizes them with a softmax over time.
It then returns the weighted mean and weighted standard deviation concatenated
on the channel dimension:

```text
input  [B, C, T]
output [B, 2C]   # [weighted mean, weighted std]
```

When `lengths=[B]` is provided, frames at `t >= lengths[b]` are excluded from
both the global context and the attention softmax, so padded batches produce
the same statistics as their trimmed counterparts. `lengths` must satisfy
`1 <= lengths[b] <= T`.

**Example:**

```python
import torch
from codon.block import AttentiveStatisticsPooling

pool = AttentiveStatisticsPooling(channels=64, attention_channels=32, global_context=True)
x = torch.randn(2, 64, 120)
y = pool(x)                                    # [2, 128]
y_masked = pool(x, lengths=torch.tensor([120, 80]))
```

**Notes:**

- `AttentiveStatisticsPooling` works purely on feature sequences and is
  independent of the backbone; pair it with `SERes2Block` blocks to build an
  ECAPA-TDNN-style speaker embedding model.
- See [ECAPA-TDNN](../model/ecapa_tdnn.md) for a complete model using this
  pooling block.
