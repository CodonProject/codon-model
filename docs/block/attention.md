# Attention Module Documentation

## Overview

The attention module provides implementations of multi-head attention mechanisms, including support for Grouped Query Attention (GQA), QK Normalization, and Gating mechanisms.

## Classes

### MultiHeadAttention

Multi-Head Attention module supporting GQA, QK Normalization, and Gating.

#### Constructor

```python
MultiHeadAttention(
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int = None,
    use_qk_norm: bool = True,
    use_gate: bool = False,
    dropout: float = 0.1,
    bias: bool = True,
    is_causal: bool = True,
    window_size: Optional[int] = None,
    chunk_size: Optional[int] = None,
    chunk_window_size: Optional[int] = None,
    sink_chunks: int = 0,
    rope_dim: int = 0,
    use_triton: bool = False,
    native_gqa: bool = False,
    value_residual: str = None,
    value_residual_lambda: float = 2.0,
    value_residual_init: float = 0.5
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| hidden_size | int | - | Size of the hidden layer |
| num_heads | int | - | Number of attention heads |
| num_kv_heads | int | None | Number of key/value heads for GQA (defaults to num_heads) |
| use_qk_norm | bool | True | Whether to apply RMSNorm to queries and keys |
| use_gate | bool | False | Whether to apply a gating mechanism |
| dropout | float | 0.1 | Dropout probability |
| bias | bool | True | Whether to use bias in linear layers |
| is_causal | bool | True | Whether to apply a causal mask |
| window_size | int | None | Sliding-window maximum index distance. `None` = full attention; `0` = each query attends only to itself. Causal: query `i` attends to `j in [i - window_size, i]` (`window_size + 1` tokens incl. itself); non-causal: `\|i - j\| <= window_size`. Chunked prefill / decode queries are right-bottom aligned with keys. Supported by the SDPA mask path, the Triton GQA kernels (prefill and decode), and KV-cache trimming (dynamic cache keeps only `window_size` past tokens + the new chunk). |
| chunk_size | int | None | Chunk-wise causal (block-causal) attention chunk length in tokens. Positions are grouped into chunks `[0, C)`, `[C, 2C)`, ...; a query sees its own chunk and earlier chunks, and `is_causal=True` additionally applies token-level causality inside each chunk (`is_causal=False` = bidirectional inside the chunk). `None` disables chunking. Requires self-attention (`kv_states` cross-attention raises `ValueError`). |
| chunk_window_size | int | None | Chunk-level sliding window: a query sees its own chunk plus the previous `chunk_window_size` chunks (`0` = own chunk only). Requires `chunk_size`. Combined with token `window_size`, both constraints apply. |
| sink_chunks | int | 0 | Number of initial chunks (chunk indices `< sink_chunks`) that every query can always attend to, on top of the chunk window. Requires `chunk_size`. Default `0`. |
| rope_dim | int | 0 | If > 0, apply partial RoPE to the last `rope_dim` dims per head; QK-norm applies to the remaining `head_dim - rope_dim` dims. Must satisfy `0 <= rope_dim < head_dim` (0 means full-head RoPE via `position_emb`) |
| use_triton | bool | False | Enable the Triton GQA kernels on CUDA prefill and decode (supports sliding window) |
| native_gqa | bool | False | Let SDPA group KV heads instead of expanding them (only worth it with a fused kernel) |
| value_residual | str | None | Value-residual mode (`identity`/`constant`/`learnable`), see `block/value_residual.py` |
| value_residual_lambda | float | 2.0 | λ used by `constant` mode |
| value_residual_init | float | 0.5 | Initial λ1/λ2 for `learnable` mode |

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| q_proj | nn.Linear | Linear layer for query projection |
| k_proj | nn.Linear | Linear layer for key projection |
| v_proj | nn.Linear | Linear layer for value projection |
| o_proj | nn.Linear | Linear layer for output projection |
| q_norm | nn.RMSNorm | Normalization layer for queries (if use_qk_norm) |
| k_norm | nn.RMSNorm | Normalization layer for keys (if use_qk_norm) |
| g_proj | nn.Linear | Linear layer for gating mechanism (if use_gate) |

#### forward()

```python
def forward(
    hidden_states: torch.Tensor,
    kv_states: torch.Tensor = None,
    attention_mask: torch.Tensor = None,
    output_attentions: bool = False,
    position_emb: BasicEmbedding = None,
    embedding_start: int = 0,
    embedding_pos: torch.Tensor = None,
    past_key_value: KVLayerCache = None,
    value_residual_state: ValueResidualState = None
) -> AttentionOutput
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| hidden_states | torch.Tensor | - | Input hidden states |
| kv_states | torch.Tensor | None | Hidden states for keys/values (defaults to hidden_states) |
| attention_mask | torch.Tensor | None | Attention mask |
| output_attentions | bool | False | Whether to output attention weights |
| position_emb | BasicEmbedding | None | Positional embedding module |
| embedding_start | int | 0 | Starting position for embedding |
| embedding_pos | torch.Tensor | None | Explicit position indices for positional embedding |
| past_key_value | KVLayerCache | None | Past key-value cache |
| value_residual_state | ValueResidualState | None | Cross-layer value-residual state |

**Returns:** `AttentionOutput` object containing:
- `output`: Output tensor
- `attention_weights`: Attention weights (if output_attentions=True)
- `past_key_value`: KV cache (if one was passed in)

#### Example Usage

```python
import torch
from codon.block import MultiHeadAttention

# Create attention module
attention = MultiHeadAttention(
    hidden_size=768,
    num_heads=12,
    num_kv_heads=4,  # GQA: 12 query heads, 4 key/value heads
    use_qk_norm=True,
    use_gate=True,
    dropout=0.1
)

# Forward pass
hidden_states = torch.randn(2, 64, 768)  # [batch, seq_len, hidden_size]
output = attention(hidden_states)
print(f"Output shape: {output.output.shape}")  # [2, 64, 768]
```

#### Sliding-Window Attention

Set `window_size` to limit the attention span (maximum index distance, aligned
with `codon.utils.mask.make_sliding_window_mask`):

```python
attention = MultiHeadAttention(
    hidden_size=768, num_heads=12, is_causal=True, window_size=511,
)

# Causal: query i sees keys [i - 511, i] -> 512 tokens including itself.
# Non-causal: |i - j| <= 511 (1023 keys around each query).
```

Behavior notes:

- `window_size >= src_len - 1` degenerates to full attention (causal or not) and
  takes the regular fast path (SDPA `is_causal` flag, Triton kernels).
- Otherwise `apply_attention` builds and caches an additive sliding-window mask
  (`[1, 1, tgt_len, src_len]`, right-bottom aligned) and adds it to any user
  `attention_mask`; SDPA is called with `is_causal=False`.
- With `use_triton=True` on CUDA, the Triton GQA prefill kernel (`tgt_len > 1`)
  and decode kernel (`tgt_len == 1`) apply the same window mask and skip key
  blocks outside the window, so cost scales with the window width instead of
  the full sequence length.
- `tgt_len != src_len` (chunked prefill): queries are aligned to the last
  `tgt_len` key positions, matching the causal-mask convention.
- Dynamic KV cache (`KVLayerCache`, non-static): the cache keeps only the
  previous `window_size` tokens plus the newly appended chunk (decode retains
  `window_size + 1` tokens), so K/V writes and attention reads stay
  `O(window_size)` per step. `seq_length` still reports the absolute token
  count and `retained_length` the number of buffered positions.
- Fixed-window cache (`KVLayerCache.enable_static_window()`, CUDA Graph): the
  buffer shape stays fixed and no trimming is done; validity and the window are
  enforced by the additive cache mask + the sliding-window mask, aligned with
  the cache's logical `seq_length`. Because that cache passes an explicit
  additive `attention_mask`, Triton (which requires `attention_mask is None`)
  is not used for static-window decode; it stays on the torch path.

#### Chunk-wise Causal Attention

Set `chunk_size` for block-causal attention over chunks aligned at index 0.
This is the usual attention layout for DiT / streaming diffusion (e.g. chunked
video or audio generation): tokens inside a chunk attend to each other and to
earlier chunks, while later chunks are invisible. `is_causal` is orthogonal —
`is_causal=True` makes attention strictly causal *within* a chunk as well.

```python
attention = MultiHeadAttention(
    hidden_size=768, num_heads=12,
    is_causal=True,          # True: causal inside each chunk; False: bidirectional
    chunk_size=16,           # 16 tokens per chunk
    chunk_window_size=2,     # own chunk + previous 2 chunks
    sink_chunks=1,           # first chunk always visible
)
```

- Validation: `chunk_size` must be a positive int (bool rejected);
  `chunk_window_size` must be an int `>= 0` and requires `chunk_size`;
  `sink_chunks` must be an int `>= 0` and requires `chunk_size`. Invalid
  combinations raise `ValueError` in `validate_chunk_attention_params`.
- Mask semantics: a query at absolute position `p` sees key `k` only if
  `k // chunk_size <= p // chunk_size`; with `chunk_window_size` it also needs
  `p // chunk_size - k // chunk_size <= chunk_window_size` or
  `k // chunk_size < sink_chunks`. `is_causal` and token `window_size` (if set)
  are intersected with the same mask. Right-bottom alignment for
  `tgt_len != src_len` uses absolute positions as for the other masks.
- `chunk_size >= src_len` covers every key in chunk 0, so all chunk settings
  degenerate to the regular full/causal fast path.
- Torch path: `apply_attention` builds/caches an additive chunk mask
  (`[1, 1, tgt_len, src_len]`) and adds it to any user `attention_mask`; the
  full attention matrix path (`output_attentions=True`) uses the same mask. When
  only block-causal chunking is active (no chunk window, sinks, token window,
  padding mask or cache `window_q_end`), SDPA runs chunk-by-chunk with growing
  key prefixes, avoiding a materialized `[tgt_len, src_len]` mask.
- `use_triton=True` on CUDA: both `triton_gqa_forward` (prefill) and
  `triton_gqa_decode` (single query / decode) accept `chunk_size`,
  `chunk_window_size` and `sink_chunks`, apply the same chunk mask, and skip
  chunk blocks excluded by the chunk window / causality. Sliding window and
  chunk window compose (token window AND chunk window). Decode's split-K path
  starts at the first key allowed by the earliest active chunk unless
  `sink_chunks > 0` (then it scans from key 0 to include the sinks).
- KV cache: dynamic `KVLayerCache` receives the chunk parameters from
  `MultiHeadAttention` and trims to the last `chunk_window_size + 1` chunks
  (chunk-aligned; decode retains the chunks covering the previous
  `chunk_window_size` chunks and the current one), combined with `window_size`
  when both are set. If `chunk_window_size` and `sink_chunks > 0` are both
  active, the cache keeps the full history (no trimming) so sinks stay
  reachable. Static window caches never trim and rely on masks.
- Cross-attention (`kv_states` different from `hidden_states`) is not supported
  with `chunk_size` and raises `ValueError`.

---

### MultiHeadAttentionKEV

Multi-Head Attention module where K = V (Key and Value are identical). Based on the paper "Do Transformers Need Three Projections?" [arXiv:2606.04032].

#### Constructor

```python
MultiHeadAttentionKEV(
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int = None,
    use_qk_norm: bool = True,
    use_gate: bool = False,
    dropout: float = 0.1,
    bias: bool = True,
    is_causal: bool = True
)
```

**Parameters:** Same as `MultiHeadAttention`.

#### Key Differences from MultiHeadAttention

1. **Single KV Projection**: Uses `kv_proj` instead of separate `k_proj` and `v_proj`
2. **Optimized KV Cache**: Can store a single tensor for both K and V when `optimize_kv_cache=True`
3. **Memory Efficient**: Reduces memory footprint by 50% for KV cache during inference
4. **Cache contracts**: Passing a cache object (`TensorLayerCache` for `optimize_kv_cache=True`,
   `KVLayerCache` for `optimize_kv_cache=False`) enables caching and returns that object;
   the legacy raw cache contract is also supported: pass a tensor / `(K, V)` tuple together
   with `use_cache=True` to keep the raw-tensor return. A raw `past_key_value` is ignored
   unless `use_cache=True`, and passing a cache object of the wrong class raises `TypeError`.

#### Example Usage

```python
import torch
from codon.block import MultiHeadAttentionKEV

# Create KEV attention module
attention = MultiHeadAttentionKEV(
    hidden_size=768,
    num_heads=12,
    num_kv_heads=4,
    use_qk_norm=True,
    dropout=0.1
)

# Forward pass with KV caching
hidden_states = torch.randn(2, 64, 768)
output = attention(
    hidden_states,
    use_cache=True
)
print(f"KV cache shape: {output.past_key_value.shape}")  # legacy raw-tensor contract
```

---

## Usage Notes

### Grouped Query Attention (GQA)

GQA reduces memory bandwidth by sharing key/value heads across multiple query heads:

```python
# GQA configuration
attention = MultiHeadAttention(
    hidden_size=768,
    num_heads=12,       # 12 query heads
    num_kv_heads=4      # 4 key/value heads (shared across 3 query heads each)
)
```

With `native_gqa=False` (the default) the KV heads are expanded to the query head
count once per call and the causal mask stays implicit. `native_gqa=True` instead
asks SDPA to group the heads — worth it only when the backend has a fused GQA
kernel; here it falls back to the math path and is 5–18× slower, so leave it off.

### QK Normalization

QK normalization improves training stability and can enable training with larger batch sizes:

```python
attention = MultiHeadAttention(
    hidden_size=768,
    num_heads=12,
    use_qk_norm=True  # Apply RMSNorm to Q and K before dot-product
)
```

Under `torch.autocast` the per-head RMSNorm runs in fp32 and promotes Q/K back
to fp32. `MultiHeadAttention` restores the autocast compute dtype (fp16/bf16)
on Q/K/V after the norm, before attention and before writing the KV cache, so
half-precision training stays on the fused half-precision SDPA kernels (and
cuDNN's fused backend, see `docs/ops/attention.md`).

### Gating Mechanism

Gating can improve model performance by dynamically scaling attention outputs:

```python
attention = MultiHeadAttention(
    hidden_size=768,
    num_heads=12,
    use_gate=True  # Apply sigmoid gating to output
)
```

### KV Caching for Inference

Caches are explicit objects, so the caller owns their lifetime:

```python
from codon.model.cache import build_cache

# Prefill
cache = build_cache(attention)
output = attention(hidden_states, past_key_value=cache)
print(cache.seq_length)          # prompt length
print(cache.capacity)            # pre-allocated slots (grows geometrically)

# Decode (subsequent steps) — reuse the same cache object
next_token = torch.randn(2, 1, 768)
output = attention(next_token, past_key_value=cache)
```

`KVLayerCache` stores keys/values in pre-allocated buffers and appends in place
instead of re-concatenating per step; see `docs/ops/attention.md` for the
measured cost of the old `torch.cat` behaviour.

`MultiHeadAttention(use_triton=True)` enables the forward-only Triton GQA fast
path on CUDA for both prefill and decode (fp16/bf16/fp32, no autograd, no
dropout/attention weights, no export tracing, no explicit `attention_mask`).
Decode reads K/V heads directly without expanding them to query heads, and
long-range decode switches to split-K flash decoding.
`TransformerDenseDecoder` / `TransformerMoEDecoder` forward the same flag to
their attention block.

---

### MultiHeadFourier

Multi-Head Fourier (MHF) module from 'Caracal: Causal Architecture via Spectral Mixing' [arXiv:2605.00292 cs.LG]. Replaces dense attention with O(L log L) frequency-domain mixing.

#### Constructor

```python
MultiHeadFourier(
    hidden_size: int,
    num_heads: int,
    **kwargs
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| hidden_size | int | - | Size of the hidden layer |
| num_heads | int | - | Number of attention heads |

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| pre_conv | nn.Conv1d | Depthwise convolution for input processing |
| ln | nn.LayerNorm | Layer normalization |
| W_V | nn.Linear | Linear projection for value stream |
| W_G1 | nn.Linear | First linear projection for gate stream |
| W_G2 | nn.Conv1d | Depthwise convolution for gate stream |
| linear | nn.Linear | Output linear layer |

#### forward()

```python
def forward(
    hidden_states: torch.Tensor,
    past_key_value: Optional[FourierLayerCache] = None,
    **kwargs
) -> AttentionOutput
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| hidden_states | torch.Tensor | - | Input hidden states |
| past_key_value | FourierLayerCache | None | Cache object; passing one enables caching. Any other type raises `TypeError` |

**Returns:** `AttentionOutput` object containing:
- `output`: Output tensor
- `attention_weights`: None (not computed in Fourier mixing)
- `past_key_value`: The `FourierLayerCache` passed in (or None when no cache was passed)

#### Example Usage

```python
import torch
from codon.block import MultiHeadFourier

# Create Fourier attention module
fourier_attn = MultiHeadFourier(
    hidden_size=768,
    num_heads=12
)

# Forward pass
hidden_states = torch.randn(2, 64, 768)  # [batch, seq_len, hidden_size]
output = fourier_attn(hidden_states)
print(f"Output shape: {output.output.shape}")  # [2, 64, 768]

# Incremental prefill / decode with the Fourier cache (chunked continuation is supported)
from codon.model.cache import FourierLayerCache, build_cache

cache = build_cache(fourier_attn)  # FourierLayerCache
prefill = fourier_attn(hidden_states[:, :32], past_key_value=cache)
chunk = fourier_attn(hidden_states[:, 32:], past_key_value=cache)  # matches a full prefill
decode = fourier_attn(hidden_states[:, :1], past_key_value=cache)
print(f"Cache length: {cache.seq_length}")
```

---

## Fourier Mixing Operation

### apply_fourier_mixing()

Perform causal mixing in the frequency domain via FFT.

```python
def apply_fourier_mixing(
    x_v: torch.Tensor,
    x_g: torch.Tensor,
    seq_len: int
) -> torch.Tensor
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| x_v | torch.Tensor | Content stream tensor [batch_size, n_heads, seq_len, d_head] |
| x_g | torch.Tensor | Gate stream tensor [batch_size, n_heads, seq_len, d_head] |
| seq_len | int | Original sequence length L |

**Returns:** Mixed sequence tensor truncated to original length.

**Algorithm:**
1. Pad sequence to length 2*L for causal FFT
2. Apply FFT to both content and gate streams
3. Multiply in frequency domain
4. Apply inverse FFT
5. Truncate to original length

#### Example Usage

```python
import torch
from codon.ops.fourier import apply_fourier_mixing

x_v = torch.randn(2, 12, 64, 64)  # [batch, heads, seq_len, d_head]
x_g = torch.randn(2, 12, 64, 64)

result = apply_fourier_mixing(x_v, x_g, seq_len=64)
print(f"Result shape: {result.shape}")  # [2, 12, 64, 64]
```
