# Diffusion Module Documentation

## Overview

Diffusion conditioning and transformer building blocks: class/global conditioning
embedding, adaLN-Zero DiT blocks (with optional cross-attention to text or any token
sequence), the final layer, and the legacy MMDiT blocks kept for backward compatibility.
The timestep embedding lives in the embedding module
(`codon.block.embedding.TimestepMLPEmbedding`, documented in
[Embedding](embedding.md)).

All blocks operate on `[B, L, D]` token sequences. The modules do not contain any training
loop or sampler; see [Sampler](../model/sampler.md) for DDPM / DDIM / flow-matching
sampling and classifier-free guidance.

## Classes

### ConditionEmbedder

Combines timestep embedding with optional class labels and global conditioning vectors.
Supports per-sample dropout to the null condition for classifier-free guidance.

```python
class ConditionEmbedder(BasicModel):
    def __init__(
        self,
        model_dim: int,
        num_classes: int = None,
        global_cond_dim: int = None,
        class_dropout_prob: float = 0.0,
        cond_dropout_prob: float = 0.0,
        bias: bool = True,
    )
    def forward(
        self,
        t_emb: torch.Tensor,
        y: torch.Tensor = None,
        cond: torch.Tensor = None,
        drop: bool = False,
    ) -> torch.Tensor
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | Conditioning dimension |
| num_classes | int | None | Number of classes; adds one extra null class at index `num_classes` |
| global_cond_dim | int | None | Dimension of the global conditioning vector `cond` |
| class_dropout_prob | float | 0.0 | Probability of replacing the class label with the null class during training |
| cond_dropout_prob | float | 0.0 | Probability of dropping the global conditioning during training |
| bias | bool | True | Whether the global projection uses bias |

The conditioning vector is
`t_emb + class_embed(y) + global_proj(cond)` (each term optional). Class `y` is
`[B]` labels; `cond` is `[B, global_cond_dim]`. `drop=True` forces the fully null
condition (no class, no global conditioning), which is what a sampler passes for the
unconditional branch of classifier-free guidance.

---

### DiTBlock

Pre-normalized DiT block with optional adaLN-Zero modulation and cross-attention.

```python
class DiTBlock(BasicModel):
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        context_dim: int = None,
        mlp_act: str = 'gelu',
        use_swiglu: bool = False,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        qk_norm: bool = False,
        bias: bool = True,
        norm_eps: float = 1e-6,
    )
    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor = None,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
        context_keep: torch.Tensor = None,
    ) -> torch.Tensor
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | - | Token hidden dimension |
| num_heads | int | - | Number of attention heads |
| mlp_ratio | float | 4.0 | MLP hidden size ratio |
| context_dim | int | None | Cross-attention context dimension; enables the cross-attention sub-block |
| mlp_act | str | 'gelu' | MLP activation |
| use_swiglu | bool | False | Use SwiGLU gating MLP instead of a plain MLP |
| dropout | float | 0.0 | MLP / FFN dropout |
| attn_dropout | float | 0.0 | Attention dropout |
| qk_norm | bool | False | QK normalization inside attention |
| bias | bool | True | Bias in linear/conv layers |
| norm_eps | float | 1e-6 | LayerNorm epsilon |

`cond` is the conditioning vector produced by `ConditionEmbedder` (`[B, model_dim]`).
When it is `None`, the block works as a plain pre-norm DiT block (no modulation, gates
are 1). With `cond`, the block uses adaLN-Zero: parameters are split into 6 chunks
(`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`) or 9 chunks when
`context_dim` is set (3 extra chunks for cross-attention). Every modulation linear and
the residual gates are zero-initialized, so the block starts as an identity mapping.

`context` is `[B, L_ctx, context_dim]`. `context_mask` is an optional `[B, L_ctx]`
mask with `1 = keep` / `0 = pad`. `context_keep` is an optional `[B]` 0/1 mask that
multiplies the cross-attention output per sample (useful for per-sample context
dropout). When `context` is `None`, cross-attention is skipped.

---

### FinalLayer

adaLN-Zero output layer for DiT.

```python
class FinalLayer(BasicModel):
    def __init__(self, model_dim: int, out_features: int, norm_eps: float = 1e-6)
    def forward(self, x: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor
```

Applies LayerNorm, optional adaLN modulation (`scale * norm + shift`), and a zero-initialized
linear projection to `out_features` per token. Without `cond` it is a plain `norm -> linear`.

---

### MMDiTBlock / MMDiTList

Legacy multimodal DiT blocks moved from the former `diffusion.py` module. Kept for
backward compatibility.

```python
class MMDiTBlock(BasicModel): ...   # MMDiTBlock(dim, cond_dim, mlp_ratio=4.0, use_swiglu=False, bidirectional_cross_attn=False)
class MMDiTList(BasicModel): ...    # forward(x, c, y) -> (x, c)
```
