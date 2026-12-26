# Embedding Module Documentation

## Overview

The embedding module provides various positional embedding implementations for transformer models, including sinusoidal embedding and rotary positional embedding (RoPE).

## Classes

### BasicEmbedding (Base Class)

Base class for positional embeddings.

#### Constructor

```python
class BasicEmbedding(BasicModel)
```

#### forward()

```python
def forward(self, x: torch.Tensor, positions: torch.Tensor = None, start_pos: int = 0) -> torch.Tensor
```

---

### TimestepEmbedding (Base Class)

Base class for timestep embeddings. Subclasses implement `get_embedding(timesteps)`;
`forward(x, timesteps)` returns `x + embedding`.

```python
class TimestepEmbedding(BasicEmbedding):
    def get_embedding(self, timesteps: Union[torch.Tensor, int]) -> torch.Tensor
```

---

### TimestepSinusoidalEmbedding

Sinusoidal timestep encoding (`[B, dim]` sin/cos features).

```python
TimestepSinusoidalEmbedding(model_dim: int, max_period: int = 10000)
```

**Input:** scalar/int or `[B]` timesteps. **Output:** `[B, model_dim]`.

---

### TimestepMLPEmbedding

Sinusoidal timestep encoding followed by an MLP. Used by DiT for discrete diffusion
steps and continuous flow times.

```python
class TimestepMLPEmbedding(TimestepEmbedding):
    def __init__(
        self,
        model_dim: int,
        embed_dim: int = 512,
        max_period: int = 10000,
        time_scale: float = 1.0,
        act_layer: str = 'silu',
    )
    def get_embedding(
        self,
        timesteps: Union[torch.Tensor, int],
        batch_size: int = None,
    ) -> torch.Tensor
    def forward(self, x: torch.Tensor, timesteps: Union[torch.Tensor, int], *args, **kwargs) -> torch.Tensor
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | Output embedding dimension |
| embed_dim | int | 512 | Sinusoidal encoding dimension fed to the MLP |
| max_period | int | 10000 | Max period of the sinusoidal frequencies |
| time_scale | float | 1.0 | Timesteps are multiplied by this before encoding (e.g. 1000 for flow time in `[0, 1]`) |
| act_layer | str | 'silu' | Activation inside the MLP |

`get_embedding` accepts a scalar or `[B]` timesteps and returns `[B, model_dim]`; an
optional `batch_size` expands a scalar timestep. `forward(x, timesteps)` adds the
embedding to `x`, following the `TimestepEmbedding` interface.

```python
import torch
from codon.block import TimestepMLPEmbedding

time_embed = TimestepMLPEmbedding(model_dim=128, embed_dim=64, time_scale=1000)
t_emb = time_embed.get_embedding(torch.rand(4))  # [4, 128]
```

---

### SinusoidalEmbedding

Sinusoidal absolute positional encoding.

#### Constructor

```python
SinusoidalEmbedding(model_dim: int, max_len: int = 131072, base: int = 500000)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | The dimension of the model |
| max_len | int | 131072 | Maximum sequence length |
| base | int | 500000 | Base for computing frequencies |

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| model_dim | int | Model dimension |
| max_len | int | Maximum sequence length |
| base | int | Base for frequency computation |
| pe | torch.Tensor | Buffer containing positional encodings |

**Formula:**
```
PE(pos, 2i) = sin(pos / base^(2i/model_dim))
PE(pos, 2i+1) = cos(pos / base^(2i/model_dim))
```

#### Example Usage

```python
import torch
from codon.block import SinusoidalEmbedding

embedding = SinusoidalEmbedding(model_dim=512, max_len=1024)
x = torch.randn(2, 64, 512)
output = embedding(x)
print(f"Output shape: {output.shape}")  # [2, 64, 512]
```

---

### RotaryEmbedding

Rotary Positional Embedding (RoPE).

#### Constructor

```python
RotaryEmbedding(model_dim: int, max_len: int = 131072, base: int = 500000)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | Model dimension (or head_dim) |
| max_len | int | 131072 | Maximum sequence length |
| base | int | 500000 | Base for computing frequencies |

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| cos_cached | torch.Tensor | Cached cosine values |
| sin_cached | torch.Tensor | Cached sine values |

#### forward()

```python
def forward(
    self,
    x: torch.Tensor,
    positions: torch.Tensor = None,
    start_pos: Union[int, torch.Tensor] = 0
) -> torch.Tensor
```

**Input shapes supported:**
- `[Batch, Seq_Len, Dim]`
- `[Batch, Head, Seq_Len, Head_Dim]`

**Performance notes (KV-cache decoding).** Single-token steps slice the cached
tables directly (`cos_cached[start_pos:start_pos + 1]`), so there is no
`arange` / gather / dtype cast per layer per token. Prefill (multi-token with a
scalar `start_pos`) reuses the sliced cos/sin tensors across layers, cached per
`(start_pos, seq_len, dtype, device)`; that removed a per-layer
`arange + gather + cast` from every forward and saved ~2.4% of an A1 8L
training step. The `positions` argument and tensor `start_pos` keep the
per-call path (positions are data-dependent). Regression tests live in
`test/test_block_optimizations.py`.

#### Example Usage

```python
import torch
from codon.block import RotaryEmbedding

rope = RotaryEmbedding(model_dim=64, max_len=1024)
x = torch.randn(2, 12, 64, 64)  # [Batch, Heads, Seq_Len, Head_Dim]
output = rope(x)
print(f"Output shape: {output.shape}")  # [2, 12, 64, 64]
```

---

### FourierRotaryEmbedding (FoPE)

Fourier Position Embedding (FoPE, Hua et al. ICML 2025, arXiv:2412.17739) — a drop-in RoPE replacement
for length generalization. Two sub-methods:

1. **Fourier Series (FS)**: every adequately-trained rotary dimension becomes a Fourier series whose
   dominant term is its original frequency plus weaker harmonic terms (std `sigma`) drawn from the other
   adequately-trained frequencies.
2. **Clip-to-Floor (CF)**: frequencies that never complete a full cycle inside the training window
   (period > `train_len`) are under-trained; they are replaced by the zero-frequency component
   (position-invariant), which carries no positional bias and extrapolates cleanly.

The class reuses `RotaryEmbedding.forward` and only rewrites the cached cos/sin tables, so position
indexing and KV-cache paths are unchanged. Coefficients are frozen and shared across heads/layers
(GQA-safe: query heads outnumber KV heads in this codebase). All buffers are non-persistent, so swapping
it in does **not** change `state_dict` keys.

Both sub-methods are independently reachable: `sigma=0.0` + `train_len=None` -> plain RoPE;
`sigma=0.0` + `train_len` -> CF only; `sigma>0` + `train_len=None` -> FS only; both set -> full FoPE.

#### Constructor

```python
FourierRotaryEmbedding(
    model_dim: int,
    max_len: int = 131072,
    base: int = 500000,
    sigma: Optional[float] = None,
    train_len: Optional[int] = None,
    num_params: Optional[float] = None
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | The dimension of the model (or head_dim), must be even |
| max_len | int | 131072 | Maximum sequence length for the position cache |
| base | int | 500000 | Base for computing frequencies |
| sigma | float/None | None | Std of the Fourier-series harmonic coefficients (Var_Freq σ). `None` derives it from `num_params` via `fope_sigma` (log10 fit of the paper's Table 3), falling back to 0.3 if neither is given |
| train_len | int/None | None | Pre-training window for the floor clip (CF); `None` disables it |
| num_params | float/None | None | Model parameter count, used to fit `sigma` by scale when `sigma` is not given |

The module-level helper `fope_sigma(num_params)` exposes the same heuristic:
piecewise-linear interpolation in `log10(params)` through the paper anchors
`(60M, 0.3)`, `(180M, 0.4)`, `(1.2B, 0.6)`, clamped outside that range. This is an
empirical fit, not a paper formula — treat it as an initialization and re-tune.

#### Example Usage

```python
import torch
from codon.block import FourierRotaryEmbedding, fope_sigma

# Full FoPE: Fourier series + floor clip to a 2048-token training window.
# sigma auto-fitted from the model's ~105M parameter count (~0.351).
fope = FourierRotaryEmbedding(model_dim=64, num_params=105_410_304, train_len=2048)
print(fope.sigma)  # ~0.351

# Manual sigma always wins over num_params:
fope_cf = FourierRotaryEmbedding(model_dim=64, sigma=0.0, num_params=105_410_304, train_len=2048)

x = torch.randn(2, 12, 32, 64)  # [Batch, Heads, Seq_Len, Head_Dim]
output = fope(x, start_pos=0)
print(f"Output shape: {output.shape}")  # [2, 12, 32, 64]
```

---

### InterleavedRotaryEmbedding

Interleaved Multimodal Rotary Positional Embedding (MRoPE-Interleave).

#### Constructor

```python
InterleavedRotaryEmbedding(
    model_dim: int,
    max_len: int = 131072,
    base: int = 500000,
    num_axes: int = 3
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | Model dimension (must be even and divisible by num_axes) |
| max_len | int | 131072 | Maximum sequence length |
| base | int | 500000 | Base for computing frequencies |
| num_axes | int | 3 | Number of positional axes (e.g., 3 for time, height, width) |

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| num_axes | int | Number of positional axes |
| axis_mask | torch.Tensor | Mask for assigning frequency channels to axes |
| interleave_idx | torch.Tensor | Indices for interleaving |

#### forward()

```python
def forward(
    self,
    x: torch.Tensor,
    positions: torch.Tensor = None,
    start_pos: int = 0
) -> torch.Tensor
```

**Input shapes supported:**
- `[Batch, Seq_Len, Dim]`
- `[Batch, Head, Seq_Len, Head_Dim]`

**Position formats:**
- 1D: `[Batch, Seq_Len]` - automatically expanded for all axes
- 2D: `[Batch, Seq_Len, num_axes]` - explicit positions per axis

#### Example Usage

```python
import torch
from codon.block import InterleavedRotaryEmbedding

# For video: time, height, width axes
rope = InterleavedRotaryEmbedding(
    model_dim=128,
    num_axes=3
)

x = torch.randn(2, 12, 64, 128)  # [Batch, Heads, Seq_Len, Head_Dim]

# Positions: [Batch, Seq_Len, num_axes]
positions = torch.randint(0, 100, (2, 64, 3))

output = rope(x, positions=positions)
print(f"Output shape: {output.shape}")  # [2, 12, 64, 128]
```

---

## Usage Patterns

### Using RoPE with Attention

```python
import torch
from codon.block import MultiHeadAttention, RotaryEmbedding

# Create attention with RoPE
hidden_size = 768
num_heads = 12
head_dim = hidden_size // num_heads

rope = RotaryEmbedding(model_dim=head_dim)
attention = MultiHeadAttention(
    hidden_size=hidden_size,
    num_heads=num_heads,
    use_qk_norm=True
)

# Forward pass with positional embedding
x = torch.randn(2, 64, 768)
output = attention(
    hidden_states=x,
    position_emb=rope,
    embedding_start=0
)
print(f"Output shape: {output.output.shape}")  # [2, 64, 768]
```

### Using Interleaved RoPE for Vision

```python
import torch
from codon.block import MultiHeadAttention, InterleavedRotaryEmbedding

# For 2D vision inputs
head_dim = 64
rope = InterleavedRotaryEmbedding(
    model_dim=head_dim,
    num_axes=2  # height, width
)

attention = MultiHeadAttention(
    hidden_size=head_dim * 8,
    num_heads=8,
    is_causal=False  # Not causal for vision
)

# Create grid positions
num_patches_h, num_patches_w = 16, 16
positions_h = torch.arange(num_patches_h)
positions_w = torch.arange(num_patches_w)
grid_h, grid_w = torch.meshgrid(positions_h, positions_w, indexing='ij')
positions = torch.stack([grid_h.flatten(), grid_w.flatten()], dim=-1)
positions = positions.unsqueeze(0).float()  # [1, 256, 2]

x = torch.randn(1, 256, 512)  # [Batch, Num_Patches, Hidden_Size]
output = attention(
    hidden_states=x,
    position_emb=rope,
    embedding_pos=positions
)
print(f"Output shape: {output.output.shape}")  # [1, 256, 512]
```

### KV Cache with RoPE

```python
import torch
from codon.block import RotaryEmbedding

rope = RotaryEmbedding(model_dim=64, max_len=1024)

# Prefill
x_prefill = torch.randn(1, 32, 64)
output_prefill = rope(x_prefill, start_pos=0)

# Decode (with KV cache)
x_decode = torch.randn(1, 1, 64)
output_decode = rope(x_decode, start_pos=32)  # Continue from position 32

print(f"Prefill output: {output_prefill.shape}")   # [1, 32, 64]
print(f"Decode output: {output_decode.shape}")    # [1, 1, 64]
```

---

## Notes

1. **RoPE vs Sinusoidal**: RoPE is generally preferred for modern transformers as it maintains relative positional information better.
2. **Head Dimension**: For multi-head attention, RoPE is typically applied per-head, so `model_dim` should be `hidden_size // num_heads`.
3. **KV Cache**: When using KV cache, use `start_pos` to correctly position the embeddings.
4. **Multimodal**: Use `InterleavedRotaryEmbedding` for multimodal inputs with multiple positional axes.
5. **Validation**: Both `SinusoidalEmbedding` and `RotaryEmbedding` validate the `max_len` and `base` parameters to ensure numerical stability.
