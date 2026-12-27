# Transformer Module Documentation

## Overview

The transformer module provides decoder layers for building transformer-based models, supporting both dense MLP and Mixture-of-Experts (MoE) feed-forward networks.

## Classes

### TransformerDenseDecoder

Transformer Decoder layer with a dense MLP feed-forward network.

#### Constructor

```python
TransformerDenseDecoder(
    model_dim: int = 1024,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    mlp_ratio: float = 4.0,
    use_mlp_gate: bool = False,
    use_qk_norm: bool = True,
    use_attn_gate: bool = False,
    attn_type: str = 'multihead',
    use_swiglu: bool = False,
    dropout: float = 0.1,
    attn_bias: bool = False,
    mlp_bias: bool = False,
    idx: Union[int, str] = None,
    attn_fuse_qkv: bool = False,
    use_triton: bool = False
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | 1024 | Model dimension |
| num_heads | int | 16 | Number of attention heads |
| num_kv_heads | int | 4 | Number of KV heads for GQA |
| mlp_ratio | float | 4.0 | Ratio of MLP hidden dimension to model dimension |
| use_mlp_gate | bool | False | Whether to use gating in MLP |
| use_qk_norm | bool | True | Whether to apply RMSNorm to queries and keys |
| use_attn_gate | bool | False | Whether to apply gating to attention output |
| attn_type | str | 'multihead' | Attention type: 'multihead' or 'fourier' |
| use_swiglu | bool | False | Whether to use SwiGLU activation |
| dropout | float | 0.1 | Dropout probability |
| attn_bias | bool | False | Whether to use bias in attention projections |
| mlp_bias | bool | False | Whether to use bias in MLP layers |
| idx | Union[int, str] | None | Layer identifier |
| use_triton | bool | False | Enable Triton GQA kernels in the MultiHeadAttention branch (CUDA prefill, inference only) |

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| idx | str | Layer identifier |
| model_dim | int | Model dimension |
| num_heads | int | Number of attention heads |
| attn_norm | nn.RMSNorm | Pre-attention normalization |
| attn | MultiHeadAttention | Multi-head attention module |
| fn_norm | nn.RMSNorm | Pre-feed-forward normalization |
| mlp | MLP | Multi-layer perceptron module |

#### forward()

```python
def forward(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor = None,
    output_attentions: bool = False,
    position_emb: BasicEmbedding = None,
    embedding_start: Union[int, torch.Tensor] = 0,
    embedding_pos: torch.Tensor = None,
    past_key_value: tuple[torch.Tensor, torch.Tensor] = None,
    use_cache: bool = False
) -> TransformerDecoderOutput
```

**Returns:** `TransformerDecoderOutput` object containing:
- `idx`: Layer identifier
- `output`: Output hidden states
- `attention_weights`: Attention weights (if output_attentions=True)
- `attention_mask`: Attention mask used
- `aux_loss`: Auxiliary loss (None for dense decoder)
- `past_key_value`: KV cache (if use_cache=True)
- `use_emb`: Positional embedding module used
- `emb_start`: Start position for embedding
- `emb_pos`: Explicit positions for embedding

#### Example Usage

```python
import torch
from codon.block import TransformerDenseDecoder

# Create decoder layer
decoder = TransformerDenseDecoder(
    model_dim=768,
    num_heads=12,
    num_kv_heads=4,
    mlp_ratio=4.0,
    use_swiglu=True,
    dropout=0.1
)

# Forward pass
hidden_states = torch.randn(2, 64, 768)
output = decoder(hidden_states)
print(f"Output shape: {output.output.shape}")  # [2, 64, 768]
```

---

### TransformerMoEDecoder

Transformer Decoder layer with a Mixture-of-Experts (MoE) feed-forward network.

#### Constructor

```python
TransformerMoEDecoder(
    model_dim: int = 1024,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    top_k: int = 2,
    num_experts: int = 8,
    num_shared_experts: int = 0,
    use_aux_loss: bool = False,
    use_expert_gate: bool = False,
    use_qk_norm: bool = True,
    use_attn_gate: bool = False,
    attn_type: str = 'multihead',
    dropout: float = 0.1,
    attn_bias: bool = False,
    idx: Union[int, str] = None,
    attn_fuse_qkv: bool = False,
    use_triton: bool = False
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model_dim | int | 1024 | Model dimension |
| num_heads | int | 16 | Number of attention heads |
| num_kv_heads | int | 4 | Number of KV heads for GQA |
| top_k | int | 2 | Number of experts to select per token |
| num_experts | int | 8 | Total number of experts |
| num_shared_experts | int | 0 | Number of shared experts |
| use_aux_loss | bool | False | Whether to compute auxiliary loss for load balancing |
| use_expert_gate | bool | False | Whether to use Gated MLP for experts |
| use_qk_norm | bool | True | Whether to apply RMSNorm to queries and keys |
| use_attn_gate | bool | False | Whether to apply gating to attention output |
| attn_type | str | 'multihead' | Attention type |
| dropout | float | 0.1 | Dropout probability |
| attn_bias | bool | False | Whether to use bias in attention projections |
| idx | Union[int, str] | None | Layer identifier |
| use_triton | bool | False | Enable Triton GQA kernels in the MultiHeadAttention branch (CUDA prefill, inference only) |

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| moe | MoE | Mixture-of-Experts module |

#### Example Usage

```python
import torch
from codon.block import TransformerMoEDecoder

# Create MoE decoder layer
decoder = TransformerMoEDecoder(
    model_dim=768,
    num_heads=12,
    num_kv_heads=4,
    top_k=2,
    num_experts=8,
    use_aux_loss=True,
    dropout=0.1
)

# Forward pass
hidden_states = torch.randn(2, 64, 768)
output = decoder(hidden_states)
print(f"Output shape: {output.output.shape}")  # [2, 64, 768]
print(f"Aux loss: {output.aux_loss}")
```

---

### _TransformerDecoder (Base Class)

Abstract base class for all transformer decoder layers.

#### Methods

| Method | Description |
|--------|-------------|
| `forward()` | Standard forward pass |
| `forward_dc()` | Forward pass using TransformerDecoderOutput object |
| `flow()` | Abstract method for feed-forward network (must be implemented by subclasses) |

---

## Data Classes

### FlowOutput

Output from the flow (feed-forward) layer.

```python
@dataclass
class FlowOutput:
    output: torch.Tensor
    aux_loss: Optional[torch.Tensor] = None
```

### TransformerDecoderOutput

Output from the Transformer Decoder layer.

```python
@dataclass
class TransformerDecoderOutput:
    idx: str
    output: torch.Tensor
    attention_weights: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    use_emb: Optional[BasicEmbedding] = None
    emb_start: Optional[int] = 0
    emb_pos: Optional[torch.Tensor] = None
```

---

## Causal Transformer Blocks

`CausalSelfAttention`, `SwiGLUFFN` and `CausalTransformerBlock` now live in
the [VAE Blocks](vae.md) package (`codon.block.vae`).

---

## Usage Patterns

### Building a Transformer Decoder Stack

Config-driven decoder stacks can be built in one call. The builder creates one
`DecoderLayer` per config, applies the final norm, and can insert Engram blocks
after chosen decoder layers:

```python
from codon.block import DecoderLayerConfig, EngramConfig, build_decoder_stack

layer_cfg = DecoderLayerConfig(
    model_dim=768, num_heads=8, num_kv_heads=4, dropout=0.0,
    attn='mha', ffn='swiglu', ffn_kwargs={'hidden_features': 1408},
)
engram_cfg = EngramConfig(
    vocab_size=16064, hidden_size=768, ngram_orders=(2, 3),
    num_heads=8, head_dim=64, table_size=5851,
)
stack = build_decoder_stack(
    layer_cfg, num_layers=6,
    engram_config=engram_cfg, engram_layers=(2,),
)
out = stack(x, input_ids=token_ids, document_ids=document_ids)
```

`cfg.build_stack(6, ...)` is the same helper as a method on `DecoderLayerConfig`.
Pass a list of per-layer configs instead of `num_layers` for heterogeneous stacks.
`engram_layers` counts decoder layers, not Stack positions; the builder validates
indices, duplicates, `hidden_size`, and refuses to split stateful residual layers
(`hyper` / `attn_res`) with an Engram.

For full manual control, the classic pattern is:

```python
import torch
import torch.nn as nn
from codon.block import TransformerDenseDecoder

class TransformerModel(nn.Module):
    def __init__(self, model_dim=768, num_layers=12, num_heads=12):
        super().__init__()
        self.decoder = nn.ModuleList([
            TransformerDenseDecoder(
                model_dim=model_dim,
                num_heads=num_heads,
                num_kv_heads=num_heads // 3,  # GQA
                use_swiglu=True,
                dropout=0.1,
                idx=str(i)
            )
            for i in range(num_layers)
        ])
    
    def forward(self, hidden_states):
        for layer in self.decoder:
            output = layer(hidden_states)
            hidden_states = output.output
        return hidden_states

# Create model
model = TransformerModel(model_dim=768, num_layers=12, num_heads=12)
x = torch.randn(2, 64, 768)
output = model(x)
print(f"Final output shape: {output.shape}")  # [2, 64, 768]
```

### Using SwiGLU Activation

SwiGLU is recommended for better performance in large models:

```python
decoder = TransformerDenseDecoder(
    model_dim=768,
    num_heads=12,
    use_swiglu=True,  # Uses SwiGLU activation in MLP
    mlp_ratio=4.0     # Hidden dimension = 768 * 4 = 3072
)
```

### MoE with Auxiliary Loss

For MoE models, enable auxiliary loss for better load balancing:

```python
decoder = TransformerMoEDecoder(
    model_dim=768,
    num_heads=12,
    num_experts=8,
    top_k=2,
    use_aux_loss=True  # Enable load balancing loss
)
```

## Config-driven layers and builders

`codon.block.transformer` can also be configured through `@configclass` objects
(`codon.block.transformer.config`) instead of positional arguments:

```python
from codon.block.transformer import DecoderLayerConfig
from codon.block import DecoderLayer

cfg = DecoderLayerConfig(
    model_dim=256, num_heads=4, num_kv_heads=2,
    attn='mha',          # registry name or nn.Module
    ffn='swiglu',        # 'swiglu' | 'moe' | 'dense' | ... or nn.Module
    attn_kwargs={'bias': True},
    dropout=0.0,
)
layer = DecoderLayer(config=cfg)   # or DecoderLayer(**cfg.to_dict())
```

Strings in `attn` / `ffn` / `norm_type` / `residual` resolve through registries in
`codon.block.transformer.builders`:

Built-in attention names:

| `attn` | Module |
|---|---|
| `'mha'` / `'multihead'` | `MultiHeadAttention` |
| `'fourier'` / `'mhf'` | `MultiHeadFourier` |
| `'linear'` / `'basic_linear'` | `BasicLinearAttention` |
| `'gdn'` / `'gated_delta'` | `GatedDeltaAttention` |
| `'kda'` / `'kimi_delta'` | `KimiDeltaAttention` |
| `'legacy'` / `'mha_legacy'` | `MultiHeadAttentionLegacy` (MLA/HCA/CSA via `attn_kwargs`, e.g. `{'q_lora_rank': ..., 'kv_lora_rank': ..., 'rope_dim': ...}`) |
| `'kev'` / `'mha_kev'` | `MultiHeadAttentionKEV` |

Extra module arguments are passed through `attn_kwargs`; for example
`attn='kda', attn_kwargs={'head_k_dim': 16, 'expand_v': 1.0}`. Any other
attention module can be registered:

```python
from codon.block.transformer.builders import (
    register_attention, register_ffn, register_norm, register_residual,
)

    register_attention('my_attn', lambda cfg: MyAttention(cfg.model_dim, **cfg.attn_kwargs))
    register_ffn('my_ffn', lambda cfg: MyFFN(cfg.model_dim, **cfg.ffn_kwargs))
```

## Stateful residual topologies (Hyper-Connections / AttnRes)

`residual` also accepts stateful topologies that carry a cross-layer residual
state. `TransformerEncoder` passes `out.residual_state` to the next layer
automatically; `out.output` remains `[B, L, D]`.

| `residual` | `residual_kwargs` | State type |
|---|---|---|
| `'hyper'` / `'hc'` | `num_streams` (default 4), `dynamic`, `tanh`, `alpha_scale`, `beta_scale`, `dropout` | `StreamResidualState` (`streams`: `[n, B, L, D]`) |
| `'attn_res'` / `'attnres'` | `block_size` (default 1) | `AttnResState` (completed blocks + partial block) |

```python
from codon.block.transformer import DecoderLayerConfig, EncoderConfig
from codon.block import DecoderLayer, TransformerEncoder

layer_cfg = DecoderLayerConfig(
    model_dim=256, num_heads=4, num_kv_heads=2,
    attn='mha', ffn='swiglu',
    residual='hyper',
    residual_kwargs={'num_streams': 4, 'dynamic': True},
)
enc_cfg = EncoderConfig(
    model_dim=256, num_heads=4, num_kv_heads=2, num_layers=6,
    residual='attn_res', residual_kwargs={'block_size': 2},
)

x = torch.randn(2, 128, 256)
encoder = TransformerEncoder(config=enc_cfg)
out = encoder(x).output

layer = DecoderLayer(config=layer_cfg)
state = layer(x).residual_state
out = layer(state).output
```

- Stateful topologies support `norm='pre'` only.
- A layer accepts either a tensor `[B, L, D]` (starts a fresh state) or the
  previous layer's `residual_state`.
- `residual_scale` scales the attention / feed-forward updates before they are
  mixed into the state.
- Layer-index-dependent initialization (HC `layer_index`, AttnRes
  `block_size` boundaries) uses `config.idx` (`0, 1, ...`); pass `idx=i` when
  building layers manually.
- KV cache / `past_key_value`, `forward_dc`, and gradient checkpointing are
  not yet supported with stateful topologies (they raise clear errors).
- `residual='hyper'` with `num_streams=1, dynamic=False` is equivalent to the
  plain pre-norm residual add.

## Encoder

`EncoderLayer` is a `DecoderLayer` whose attention is bidirectional
(`is_causal=False`) by default; `TransformerEncoder` stacks encoder layers and
applies a final norm:

```python
from codon.block.transformer import EncoderConfig
from codon.block import TransformerEncoder

cfg = EncoderConfig(
    model_dim=256, num_heads=4, num_kv_heads=2, num_layers=6,
    attn='mha', ffn='swiglu', dropout=0.0,
)
encoder = TransformerEncoder(config=cfg)
out = encoder(x, attention_mask=mask).output   # [B, L, 256]
```

Pass `is_causal=True` to `EncoderLayer` (or `config.attn_kwargs={'is_causal': True}`)
to get causal attention inside the encoder stack.
