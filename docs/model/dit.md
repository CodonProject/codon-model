# DiT Documentation

## Overview

`DiT` is a generic Diffusion Transformer denoiser for **images** (`input_dim=2`,
inputs `[B, C, H, W]`) and **audio** (`input_dim=1`, inputs `[B, C, T]`). It patches the
input with a strided convolution, adds positional embeddings, runs a stack of
`DiTBlock`s with adaLN-Zero conditioning, and projects back to the original spatial
shape. It is a pure denoising model (epsilon / velocity / x0 predictor) and contains no
sampling loop; combine it with the samplers in [Sampler](sampler.md).

## Classes

### DiT

```python
class DiT(BasicModel):
    def __init__(
        self,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        in_channels: int = 4,
        out_channels: int = None,
        input_dim: int = 2,
        patch_size: int = 2,
        mlp_ratio: float = 4.0,
        num_classes: int = None,
        class_dropout_prob: float = 0.0,
        global_cond_dim: int = None,
        cond_dropout_prob: float = 0.0,
        context_dim: int = None,
        context_dropout_prob: float = 0.0,
        learn_sigma: bool = False,
        pos_embed: str = 'sincos',
        input_size: int = None,
        max_length: int = None,
        time_scale: float = 1.0,
        time_freq_dim: int = 256,
        time_max_period: int = 10000,
        mlp_act: str = 'gelu',
        use_swiglu: bool = False,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        qk_norm: bool = False,
        bias: bool = True,
        norm_eps: float = 1e-6,
        chunk_size: int = None,
        chunk_window_size: int = None,
        sink_chunks: int = 0,
    )
    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor = None,
        cond: torch.Tensor = None,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
        context_keep: torch.Tensor = None,
        drop_condition: bool = False,
        hidden_layer_indices: Union[int, Sequence[int]] = None,
    ) -> torch.Tensor
```

**Key parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| hidden_size | int | 768 | Transformer hidden dimension |
| depth | int | 12 | Number of `DiTBlock`s |
| num_heads | int | 12 | Attention heads per block |
| in_channels | int | 4 | Input channels |
| out_channels | int | `in_channels` | Output channels per patch |
| input_dim | int | 2 | `2` = image (`[B, C, H, W]`), `1` = audio / 1D (`[B, C, T]`) |
| patch_size | int | 2 | Patch size (kernel = stride = patch_size) |
| num_classes | int | None | Class-label conditioning (adds one null class for CFG) |
| global_cond_dim | int | None | Global conditioning vector dimension |
| context_dim | int | None | Cross-attention context dimension (text / embeddings) |
| learn_sigma | bool | False | Predict both epsilon and variance (output channels `2 * out_channels`) |
| pos_embed | str | 'sincos' | `'sincos'` (dynamic), `'learned'` or `'none'` |
| input_size | int | None | Training image size `H == W` (required for learned 2D positions) |
| max_length | int | None | Training audio length (required for learned 1D positions) |
| time_scale | float | 1.0 | Rescale `t` before timestep encoding (use `1000` when `t` is in `[0, 1]`) |
| context_dropout_prob | float | 0.0 | Per-sample probability of dropping the cross-attention context during training |
| chunk_size | int | None | Chunk-wise causal self-attention chunk length (block-causal; tokens in a chunk see each other and earlier chunks). Passed to each `DiTBlock` → `MultiHeadAttention` |
| chunk_window_size | int | None | Chunk-level sliding window (own chunk + previous N chunks); requires `chunk_size` |
| sink_chunks | int | 0 | Number of initial chunks always visible to every query; requires `chunk_size` |

**Conditioning:**

- Timestep: `TimestepMLPEmbedding` (sinusoidal + MLP, see
  [Embedding](../block/embedding.md)), with `time_max_period` / `time_freq_dim`.
- Class labels `y` (`[B]` long) and/or global vector `cond` (`[B, global_cond_dim]`),
  embedded by `ConditionEmbedder`; during training each is dropped per sample to its
  null value with `class_dropout_prob` / `cond_dropout_prob`.
- Cross-attention context `context` (`[B, L, context_dim]`) with optional boolean-ish
  `context_mask` (`[B, L]`, 1 = keep, 0 = pad), dropped per sample with
  `context_dropout_prob`.
- `drop_condition=True` disables all conditioning (null class, null global, no context),
  the unconditional forward used by classifier-free guidance.
- `context_keep` explicitly overrides the per-sample context keep mask
  (`[B]` 0/1); 0 removes the context for that sample.

**Shapes:**

- Image: input `[B, C, H, W]` → output `[B, out_channels * (2 if learn_sigma else 1), H, W]`.
  Any `H, W` are supported: the input is zero-padded to a multiple of `patch_size`,
  and the output is cropped back. `'sincos'` positions are generated dynamically for
  any patch grid; `'learned'` positions are interpolated when the grid differs from
  the learned one.
- Audio: input `[B, C, T]` → output `[B, out_channels * (2 if learn_sigma else 1), T]`,
  same padding/cropping for non-divisible `T`.

Initialization: linear / conv weights truncated normal (`std=0.02`), embeddings normal
(`std=0.02`), biases zero; the adaLN modulation linears and final projection are zeroed
afterwards so the final layer and gated residuals start at identity.

**Chunk-wise causal attention:**

`chunk_size` switches the self-attention inside every block to block-causal
attention over `patch_size`-sized tokens: patch tokens are grouped into chunks
of `chunk_size` tokens, and each token attends to its own chunk and earlier
chunks (cross-attention to `context` stays full attention). Optional
`chunk_window_size` restricts the visible chunk distance and `sink_chunks` keeps
the first chunks visible. Token-level `is_causal=True` / `False` is orthogonal;
DiT self-attention is non-causal inside a chunk (no mask on later tokens of the
same chunk), which is the standard block-causal layout for streaming diffusion.

```python
model = DiT(
    hidden_size=256, depth=4, num_heads=4, in_channels=3, out_channels=3,
    input_dim=2, patch_size=4,
    chunk_size=16,         # 16 patch tokens per chunk
    chunk_window_size=2,   # own chunk + previous 2
    sink_chunks=1,
)
```

## Example Usage

```python
import torch
from codon.impl import DiT

# Image DiT with class + global conditioning
model = DiT(
    hidden_size=256, depth=4, num_heads=4, in_channels=3, out_channels=3,
    input_dim=2, patch_size=4, num_classes=10, global_cond_dim=None,
)
x = torch.randn(2, 3, 30, 34)          # non-divisible sizes are fine
t = torch.randint(0, 1000, (2,))
y = torch.randint(0, 10, (2,))
out = model(x, t, y=y)
print(out.shape)                       # [2, 3, 30, 34]

# Audio DiT with cross-attention context and per-sample context dropout
audio_model = DiT(
    hidden_size=128, depth=2, num_heads=4, in_channels=1, out_channels=1,
    input_dim=1, patch_size=4, context_dim=32, context_dropout_prob=0.1,
    time_scale=1000.0,                  # flow-matching time in [0, 1]
)
x = torch.randn(2, 1, 1000)
t = torch.rand(2)
ctx = torch.randn(2, 16, 32)
mask = torch.ones(2, 16)
mask[1, 10:] = 0
v = audio_model(x, t, context=ctx, context_mask=mask)
print(v.shape)                         # [2, 1, 1000]

# Unconditional branch for CFG
v_uncond = audio_model(x, t, drop_condition=True)
```

## Intermediate Hidden States

Pass ``hidden_layer_indices`` to `forward` to also return the token features
after selected DiT blocks (before `FinalLayer` and unpatchify), shaped
``[B, N, hidden_size]`` where ``N = gh * gw`` for images and ``N = nt`` for
audio. The normal output is unchanged and the default (`None`) still returns
only the tensor, so existing callers keep working.

```python
# Single layer: returns (output, hidden) with hidden [B, N, hidden_size]
out, hidden = model(x, t, hidden_layer_indices=2)

# Multiple layers: returned in the requested order as a list
out, hidden_list = model(x, t, hidden_layer_indices=[1, 3])
```

This is intended for representation alignment (REPA). The trainable projector
and the loss live in `codon/loss/repa.py`:

```python
from codon.loss.repa import REPALoss

repa = REPALoss(hidden_size=model.hidden_size, z_dim=768)   # projector_dim=2048
out, hidden = model(x_t, t, hidden_layer_indices=2)

# frozen encoder features on the clean input, matching the DiT token grid
with torch.no_grad():
    target = encoder_features                       # [B, N, z_dim]

loss_out = repa(hidden, target)                     # LossOutput(loss=...)
total_loss = diffusion_loss + 0.5 * loss_out.loss
```

The target features are detached inside the loss, so gradients only update the
DiT and the REPA projector. ``REPALoss`` is also registered as ``'repa'`` and can
be built with ``build_loss('repa', hidden_size=..., z_dim=...)``.

## Notes

1. **No sampler inside**: `DiT.forward` predicts noise/velocity/`x0` (depending on the
   training objective); sampling lives in `codon/sampler/`.
2. **Cross-attention context is optional**: without `context_dim` the model uses only
   timestep + class/global conditioning.
3. **Patch padding**: inputs need not be divisible by `patch_size` for either modality.
