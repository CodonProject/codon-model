# VAE Blocks

Parameterizable building blocks for causal audio VAEs and other causal
autoencoders. They live in the `codon/block/vae/` package and are re-exported
from `codon.block`:

```python
from codon.block.vae import (
    CausalAudioVAE,
    CausalAudioVAEEncoder,
    CausalAudioVAEDecoder,
    CausalAudioEncoderState,
    CausalAudioDecoderState,
    CausalAudioVAEState,
    CausalResidualBlock,
    CausalUpsampleBlock,
    CausalUpsampleState,
    CausalSelfAttention,
    SwiGLUFFN,
    CausalTransformerBlock,
)
```

`codon/block/vae/causal_audio.py` contains the causal audio VAE encoder /
decoder blocks and their streaming states; `codon/block/vae/causal_audio_vae.py`
contains the `CausalAudioVAE` model wrapper; `codon/block/vae/blocks.py`
contains the causal decoder residual / upsampling blocks;
`codon/block/vae/transformer.py` contains the causal Transformer encoder
blocks.

## Causal Audio VAE Encoder & Decoder

`CausalAudioVAEEncoder` (causal convolution stem + windowed causal Transformer
blocks + latent projection) and `CausalAudioVAEDecoder` (latent projection +
causal transposed-convolution upsampling + causal residual blocks) are
parameterizable blocks in `codon/block/vae/causal_audio.py`:

```python
from codon.block.vae import (
    CausalAudioVAEEncoder,
    CausalAudioVAEDecoder,
    CausalAudioEncoderState,
    CausalAudioDecoderState,
)

encoder = CausalAudioVAEEncoder()
decoder = CausalAudioVAEDecoder()
state = encoder.init_state(batch_size=1)
latent = encoder(torch.randn(1, 1, 16000), state=state)   # [1, 96, 50]
wave = decoder(latent)                                    # [1, 1, 16000]
```

Both take every structural option as keyword arguments (widths, kernels,
strides, layers, heads, SwiGLU width, dropout, normalization epsilon, weight
norm, etc.) and expose `init_state(...)` for streaming. State containers:
`CausalAudioEncoderState` (stem `CausalConvState`s + per-block `KVLayerCache`),
`CausalAudioDecoderState` (per-stage `CausalUpsampleState` + final
`CausalConvState`), and `CausalAudioVAEState` (encoder + decoder pair, with
`reset()` and `to()`). See [CausalAudioVAE](../model/causal_audio_vae.md) for
the default 42M preset, full argument list, and streaming example.

---

## Causal Residual & Upsampling Blocks

### CausalResidualBlock

Causal residual convolution block used by causal waveform decoders. The
residual branch is `CausalConv → LayerNorm(channel_first=True) → activation →
dropout`; the output is `x + residual_scale * branch`. Every structural
option is configurable.

```python
class CausalResidualBlock(
    channels: int,
    kernel_size: int | tuple = 3,
    dilation: int | tuple = 1,
    groups: int = 1,
    bias: bool = True,
    weight_norm: bool = False,
    dropout: float = 0.0,
    activation: str | None = 'silu',
    norm_eps: float = 1e-6,
    residual_scale: float = 1.0,
    dim: int = 1,
)
```

Attributes: `conv` (`CausalConv`), `norm` (`LayerNorm`), `act`, `dropout`.
`forward(x, state=None)` accepts a `CausalConvState` for chunked streaming;
`init_state(batch_size, device=None, dtype=None)` creates one.

```python
from codon.block.vae import CausalResidualBlock

block = CausalResidualBlock(32, kernel_size=3, dilation=2, dim=1)
assert block(torch.randn(2, 32, 100)).shape == (2, 32, 100)
```

### CausalUpsampleBlock

Causal transposed-convolution upsampler followed by `num_res_blocks` causal
residual blocks. `up` is a `CausalConvTranspose` (kernel defaults to
`2 * stride`) followed by channel-first LayerNorm, activation and dropout;
residual blocks are configurable through `kernel_size`, `dilation`, `groups`,
`bias`, `weight_norm`, `dropout`, `activation`, `norm_eps` and
`residual_scale`. Upsampling options are `upsample_kernel_size`,
`upsample_dilation`, `upsample_groups`, `upsample_bias` and
`upsample_weight_norm`.

```python
from codon.block.vae import CausalUpsampleBlock

block = CausalUpsampleBlock(16, 32, stride=4, num_res_blocks=2)
state = block.init_state(2)
x = torch.randn(2, 16, 11)
full = block(x)
streamed = torch.cat([
    block(x[..., :5], state=state), block(x[..., 5:], state=state)
], dim=-1)
assert torch.allclose(full, streamed, atol=1e-5)
```

`CausalUpsampleState` holds one `CausalConvTransposeState` (`up`) and one
`CausalConvState` per residual block (`res`), with `reset()` and `to()`.
These blocks are used by [CausalAudioVAE](../model/causal_audio_vae.md).

---

## Causal Transformer Blocks

`CausalSelfAttention`, `SwiGLUFFN` and `CausalTransformerBlock` are
parameterizable pre-norm causal Transformer components used by causal audio
models. They wrap the shared `MultiHeadAttention`, `MLP.SwiGLU` and
`LayerNorm` components and support the library's sliding-window KV cache.

```python
class CausalSelfAttention(
    model_dim: int,
    num_heads: int,
    window_size: int | None = None,
    num_kv_heads: int | None = None,
    qk_norm: bool = False,
    use_gate: bool = False,
    dropout: float = 0.0,
    bias: bool = False,
    rope_dim: int = 0,
    use_triton: bool = False,
    native_gqa: bool = False,
    fuse_qkv: bool = False,
    is_causal: bool = True,
    chunk_size: int | None = None,
    chunk_window_size: int | None = None,
    sink_chunks: int = 0,
)
```

`window_size` follows the token-count convention: it is the number of
attended tokens **including** the query token (`None` = full causal
attention). `MultiHeadAttention` counts the maximum index distance, so the
block forwards `window_size - 1` internally. `forward(x, past_key_value=None)`
returns the attention output tensor; `past_key_value` is a `KVLayerCache`.

```python
class SwiGLUFFN(
    model_dim: int,
    hidden_dim: int | None = None,
    mlp_ratio: float = 4.0,
    bias: bool = False,
    dropout: float = 0.0,
)
```

`hidden_dim=None` uses `max(1, int(model_dim * mlp_ratio))`. The wrapped MLP
is `MLP.SwiGLU` (gate projection + up projection + SiLU + down projection).

```python
class CausalTransformerBlock(
    model_dim: int,
    num_heads: int,
    swiglu_hidden: int | None = None,
    window_size: int | None = None,
    mlp_ratio: float = 4.0,
    num_kv_heads: int | None = None,
    qk_norm: bool = False,
    use_gate: bool = False,
    attention_bias: bool = False,
    mlp_bias: bool = False,
    dropout: float = 0.0,
    attn_dropout: float = 0.0,
    mlp_dropout: float = 0.0,
    norm_eps: float = 1e-6,
    rope_dim: int = 0,
    use_triton: bool = False,
    native_gqa: bool = False,
    fuse_qkv: bool = False,
    chunk_size: int | None = None,
    chunk_window_size: int | None = None,
    sink_chunks: int = 0,
    is_causal: bool = True,
    residual_scale: float = 1.0,
)
```

Attributes: `norm1`, `attn` (`CausalSelfAttention`), `norm2`, `ffn`
(`SwiGLUFFN`), `dropout`. Each residual branch is scaled by
`residual_scale`. `forward(x, past_key_value=None)` processes tokens `[B, T, D]`.

```python
from codon.block.vae import CausalTransformerBlock

block = CausalTransformerBlock(
    64, 4, swiglu_hidden=160, window_size=32, qk_norm=True
)
assert block(torch.randn(2, 12, 64)).shape == (2, 12, 64)
```

```python
from codon.model.cache import KVLayerCache
from codon.block.vae import CausalTransformerBlock

block = CausalTransformerBlock(64, 4, swiglu_hidden=160, window_size=8)
cache = KVLayerCache()
x = torch.randn(1, 20, 64)
full = block(x)
streamed = torch.cat([
    block(x[:, :7], past_key_value=cache),
    block(x[:, 7:], past_key_value=cache),
], dim=1)
assert torch.allclose(full, streamed, atol=1e-5)
```

---

## Related Documentation

- [Causal Audio VAE](../model/causal_audio_vae.md)
- [Convolution](conv.md) — `CausalConv`, `CausalConvTranspose`, `CausalConvState`
- [Attention](attention.md) — `MultiHeadAttention`
- [Causal chunk attention](attention.md#chunk-wise-causal-attention)
