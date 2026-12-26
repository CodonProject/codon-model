# Attention Operations Documentation

## Overview

Core attention operations for transformer models.

## Data Classes

### AttentionOutput

Output of the attention mechanism.

```python
@dataclass
class AttentionOutput:
    output: torch.Tensor
    attention_weights: Optional[torch.Tensor] = None
    past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
```

---

## Functions

### apply_attention()

Compute scaled dot-product attention.

```python
def apply_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor = None,
    output_attentions: bool = False,
    is_causal: bool = None,
    dropout: float = 0.0,
    enable_gqa: bool = False,
    additive_mask: bool = False,
    window_size: int = None,
    window_q_end: int = None,
    chunk_size: int = None,
    chunk_window_size: int = None,
    sink_chunks: int = 0
) -> AttentionOutput
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| query_states | torch.Tensor | - | Query states tensor |
| key_states | torch.Tensor | - | Key states tensor |
| value_states | torch.Tensor | - | Value states tensor |
| attention_mask | torch.Tensor | None | Attention mask (0/1 or additive) |
| output_attentions | bool | False | Whether to output attention weights |
| is_causal | bool | None | Whether to apply causal mask |
| dropout | float | 0.0 | Dropout probability |
| enable_gqa | bool | False | Pass `enable_gqa=True` to SDPA instead of expanding KV heads |
| additive_mask | bool | False | Declare `attention_mask` additive (skips the float 0/1 detection host sync; used by the fixed-window decode cache) |
| window_size | int | None | Sliding-window maximum index distance. Causal: `j in [p - window_size, p]` (`window_size + 1` tokens incl. itself); non-causal: `\|p - j\| <= window_size`; `None` = full attention. A window `>= src_len - 1` degenerates to the full/causal fast path |
| window_q_end | int | None | Absolute position (one past) of the last query for window alignment; defaults to `src_len`. Static KV windows pass `seq_length` because the buffer is longer than the valid prefix |
| chunk_size | int | None | Chunk-wise causal (block-causal) attention chunk length. Positions `p` are grouped by `p // chunk_size`; a query sees keys in its own chunk and earlier chunks. `is_causal` additionally constrains tokens inside each chunk (`False` = bidirectional inside a chunk). `None` disables chunking; `>= src_len` degenerates to the full/causal path. Only positive ints are accepted |
| chunk_window_size | int | None | Chunk-level window: keeps own chunk plus previous `chunk_window_size` chunks (`0` = own chunk only). Requires `chunk_size`. Composes with token `window_size` by intersection |
| sink_chunks | int | 0 | Number of initial chunks (`k // chunk_size < sink_chunks`) always visible to every query, in addition to the chunk window. Requires `chunk_size` |

`enable_gqa=True` is only profitable when the backend has a fused grouped-query
kernel. On backends where it falls back to the math implementation it is much
slower than expanding the KV heads once — measure before turning it on. If the
KV head count differs from the query head count and `enable_gqa=False`, K/V heads
are expanded here with `repeat_interleave`.

**Input shapes:**
- `query_states`: `[batch, query_heads, q_len, head_dim]`
- `key_states`: `[batch, key_heads, k_len, head_dim]`  
- `value_states`: `[batch, key_heads, v_len, head_dim]`

**Returns:** `AttentionOutput` containing:
- `output`: Attention output `[batch, heads, q_len, head_dim]`
- `attention_weights`: Attention weights (if output_attentions=True)
- `past_key_value`: Not used in this function (always None)

#### Example Usage

```python
import torch
from codon.ops import apply_attention, AttentionOutput

# Create dummy tensors
batch_size = 2
num_heads = 12
seq_len = 64
head_dim = 64

Q = torch.randn(batch_size, num_heads, seq_len, head_dim)
K = torch.randn(batch_size, num_heads, seq_len, head_dim)
V = torch.randn(batch_size, num_heads, seq_len, head_dim)

# Apply attention
output = apply_attention(
    query_states=Q,
    key_states=K,
    value_states=V,
    is_causal=True,
    output_attentions=True
)

print(f"Output shape: {output.output.shape}")            # [2, 12, 64, 64]
print(f"Attention weights shape: {output.attention_weights.shape}")  # [2, 12, 64, 64]
```

---

## Usage Patterns

### Causal Attention

```python
output = apply_attention(
    Q, K, V,
    is_causal=True  # Automatically applies causal mask
)
```

### With Attention Mask

```python
# Create padding mask
mask = torch.ones(batch_size, seq_len)
mask[:, 32:] = 0  # Mask out last 32 positions

output = apply_attention(
    Q, K, V,
    attention_mask=mask,
    is_causal=True
)
```

### Sliding-Window Attention

```python
output = apply_attention(
    Q, K, V,
    is_causal=True,
    window_size=3,   # query i attends to keys i-3 .. i
)
```

The window mask is built and cached as an additive mask `[1, 1, tgt_len,
src_len]` (right-bottom aligned: query position `p = i + (src_len - tgt_len)`),
so chunked prefill / decode align with the cache. It is added to any user
`attention_mask` (padding + window), and SDPA is called with `is_causal=False`.
`output_attentions=True` uses the same combined mask on the hand-written path.
On CUDA prefill, `triton_gqa_forward(..., window_size=W)` implements the same
window and skips out-of-window key blocks; on CUDA decode (`q_len == 1`),
`triton_gqa_decode(..., window_size=W)` does the same without expanding KV
heads. With `MultiHeadAttention`, a dynamic `KVLayerCache` additionally trims
its buffer to the previous `window_size` tokens plus the new chunk.

### Chunk-wise Causal Attention

```python
output = apply_attention(
    Q, K, V,
    is_causal=True,        # also causal inside each chunk; False = block-causal only
    chunk_size=16,
    chunk_window_size=2,   # own chunk + previous 2 chunks
    sink_chunks=1,         # first chunk always visible
)
```

Chunks are aligned at absolute index 0 (`p // chunk_size`), using right-bottom
aligned query positions when `tgt_len != src_len`. The mask is cached as an
additive `[1, 1, tgt_len, src_len]` tensor and intersect-combined with any user
`attention_mask` and token `window_size`. When only plain block-causal chunking
is active (no chunk window / sinks / padding / token window / static cache
offset), SDPA is run chunk-by-chunk over growing key prefixes, so no quadratic
mask is materialized. `triton_gqa_forward` and `triton_gqa_decode` accept the
same arguments and use chunk-aligned block skipping.

### KV Cache Support

```python
# Prefill
output = apply_attention(Q_prefill, K_prefill, V_prefill, is_causal=True)

# Decode (with cached KV)
# K_cache includes both past and current keys
output = apply_attention(
    Q_decode,  # Only current query
    K_cache,   # Past + current keys
    V_cache,   # Past + current values
    is_causal=True
)
```

---

## Notes

1. **Mask dtype**: an explicit mask is built in the *query* dtype, and the
   backend receives it as an additive mask. Building it in fp32 (the old
   behaviour) breaks bf16, because the fp32 mask upcasts the scores and the
   softmax weights then cannot be multiplied by the bf16 values.
2. **Causal masking**: `is_causal=True` with `q_len == k_len` is a flag passed to
   SDPA, so no `[q_len, k_len]` tensor is materialised. That tensor used to be
   built on every call — 36 MB at L=768, 66 MB at L=2048, 172 MB at L=4096,
   plus its construction time.
3. **Decode does not need a mask**: a single query token attends to every key,
   so `q_len == 1` skips both causal and explicit masking regardless of
   `is_causal`.
4. **Chunked prefill** (`q_len < k_len` with `is_causal=True`) still needs an
   explicitly aligned mask (`diagonal = k_len - q_len`); it is built only for
   that case.
5. **Mask Format**: Accepts both binary masks (0/1) and additive masks
   (`-inf` / 0). A binary mask is detected by `0 <= v <= 1`; anything else is
   treated as additive and passed through unchanged.
6. **Backend probe**: SDPA is used whenever it accepts the call; the manual
   `matmul → softmax → matmul` path is only entered for `output_attentions=True`
   or on backend refusal. It materialises the full score matrix, so it costs
   much more memory (measured 677 MB vs 58 MB for bf16 `[2,8,2048,96]`).
7. **cuDNN fused attention**: for CUDA fp16/bf16 queries with `head_dim <= 128`
   (and a multiple of 8), compute capability >= 8 and `dropout < 1`,
   `apply_attention` first tries SDPA inside
   `torch.nn.attention.sdpa_kernel(SDPBackend.CUDNN_ATTENTION)`; if the kernel
   rejects the call it retries with the default backend order before falling
   back to the manual path. Other shapes/dtypes keep the default order.
   `CODON_DISABLE_CUDNN_ATTENTION=1` disables this opt-in.
   QK RMSNorm is an autocast fp32 op, so under `torch.autocast` it promotes
   Q/K back to fp32; `MultiHeadAttention` casts Q/K/V to the autocast compute
   dtype after the norm (before attention and before the KV-cache write) —
   without that cast attention silently runs in fp32 and never reaches the
   fused half-precision kernels. In an 8-layer MotifA1 (dim 768, bf16, seq
   1024, 3-step profile) attention kernel time went from mem-efficient
   fwd 9.12 ms + bwd 38.09 ms to cuDNN fwd 6.25 ms + bwd 16.48 ms. Laptop
   clocks drift, so treat these as indicative.

---

## Performance Notes

Measured on an RTX 5070 Laptop (8 GB, torch 2.13.0+cu132), bf16, query
`[2, 8, L, 96]`, key/value `[2, 2, L, 96]`, min of repeats. Laptop clocks drift
by 30–50%, so treat these as orders of magnitude, not as precise constants.

| Case | L=768 | L=2048 |
|------|-------|--------|
| `apply_attention`, causal, expand GQA (`enable_gqa=False`) | 0.20 ms / 46 MB | 1.0–2.5 ms / 69 MB |
| `apply_attention`, causal, `enable_gqa=True` | 1.8 ms | 11.8 ms |
| `apply_attention`, additive mask path | 0.6 ms | 4.7 ms |
| Full `MultiHeadAttention` layer (projections + norms + gate) | 0.65 ms / 54 MB | 1.6–1.8 ms / 82 MB |

Two findings worth remembering:

- `torch.nn.functional.scaled_dot_product_attention` picks the memory-efficient
  kernel here; flash is unavailable (`No available kernel`) for these shapes on
  this GPU. The memory-efficient kernel is ~10× faster than the math fallback.
- `enable_gqa=True` has no memory-efficient kernel, so it falls back to math and
  is 5–18× slower than expanding KV heads. Keep `native_gqa=False` (the default
  in `MultiHeadAttention`) unless a fused GQA kernel is verified present.

### Triton GQA Decode & Causal Prefill (measured 2026-12)

RTX 5070 Laptop (8 GB), torch 2.13.0+cu132, bf16/fp16; min/median of repeats.
Laptop clocks drift, so treat these as indicative.

- Causal prefill block skipping (`L=4096, B=1, H=8, D=64`): bf16 causal Triton
  `2.40 ms` vs non-causal `4.05 ms` (was about `3.9 ms` before); fp16 causal
  `2.00 ms` vs `3.55 ms` (was about `4.17 ms`). SDPA causal (`1.65 ms` bf16 /
  `1.50 ms` fp16) is still faster for full non-window attention.
- Raw decode (`q_len=1`, expanded-KV SDPA vs `triton_gqa_decode`), bf16
  `B=1, H_q=32, H_kv=8, D=128`: `L_kv=8192` no window `1.11 ms → 0.41 ms`
  (2.7×); window 128 `~0.05 ms` (about 22× vs expanded SDPA); window 512
  `~0.075 ms`. With `enable_gqa=True` SDPA, `L_kv=8192` no window is `0.28 ms`
  — faster than Triton decode when no window is involved, but
  `MultiHeadAttention` defaults to `native_gqa=False`.
- Full `MultiHeadAttention` decode layer (`hidden=2048, H_q=16, H_kv=4, D=128`,
  bf16, `use_qk_norm=False`, `is_causal=True`, cache reset to `L_kv` per call):
  `L_kv=8192` no window torch `1.49 ms` → Triton `0.69 ms` (2.1×);
  `L_kv=2048` `0.49 ms → 0.39 ms`; `L_kv=512` `0.36 ms → 0.41 ms` (slightly
  slower); window 512 (cache trimmed to 513 keys) Triton is about equal to
  torch (`0.63 ms` vs `0.69 ms` at `L_kv=8192`).

---

## KV Cache

`codon.model.cache.KVLayerCache` pre-allocates the key/value buffers and grows
them geometrically (`grow_factor=2.0`, `min_grow=64`), exposing `k`/`v` as
`narrow(...)` views of the logical length. The older implementation concatenated
a fresh tensor on every step, which copies O(seq_len) bytes per layer per token.

When sliding-window attention is used, `MultiHeadAttention` passes
`window_size` to `KVLayerCache.update(...)`: after appending `n` tokens the cache
compacts in place to `min(total_tokens, window_size + n)` retained positions
(decode keeps `window_size + 1`). `seq_length` remains the absolute token count
while `retained_length` is the number of positions actually held. Static
(fixed-window) caches never trim and rely on the mask instead.

With chunk-wise causal attention, `KVLayerCache.update(...)` additionally
aligns trimming to chunk boundaries and keeps the chunks covering the previous
`chunk_window_size` chunks plus the current/decode chunk. When `sink_chunks > 0`
and a chunk window is active, the dynamic cache keeps the full history so the
sink chunks stay reachable; static caches never trim.

Measured single-layer update, bf16 `[2, 8, S, 96]`, 32 steps:

| Context | Pre-allocated | `torch.cat` per step |
|---------|---------------|----------------------|
| 1024 | 2.5 ms | 0.5 ms |
| 4096 | 0.9 ms | 4.5 ms |
| 8192 | 1.0 ms | 9.5 ms |

The pre-allocated path is flat (~30–80 µs/step); concatenation grows linearly
(~17 → 140 → 298 µs/step) and additionally churns the allocator, which at 8k
context produced occasional 40 ms/step stalls. For a single layer the end-to-end
decode difference is hidden under launch overhead; it matters at depth.

---

## Triton Kernels & Compatibility

Triton kernels live in `codon/ops/attn_cuda/` and are **opt-in** (`use_triton=True`).
`codon/ops/attn_cuda/_dispatch.py` centralises eligibility so blocks and kernels agree:

| Requirement | `triton_attention_eligible` |
|-------------|-----------------------------|
| Device / Triton | CUDA and Triton available |
| Dtype | fp16 / bf16 / fp32 (`TRITON_ATTN_DTYPES`) |
| Shape | `q_len > 1` (prefill) by default; `allow_single_query=True` (used by `MultiHeadAttention`) also accepts `q_len == 1` (decode kernel) |
| Features | no `output_attentions`, no dropout, no explicit `attention_mask` |
| Autograd | forward-only kernels — rejected when grad is enabled and an input requires grad |
| Export | not eligible under `is_exporting()` / FakeTensor / meta tensors (falls back to torch) |
| Dims | power-of-two head dims `>= 16`; GQA also requires `num_heads % num_kv_heads == 0` |

Kernel-specific notes:

- **GQA** (`triton_gqa_forward` / `triton_gqa_decode`): `triton_gqa_forward`
  supports `is_causal` (right-bottom aligned for `q_len != kv_len`) and
  `window_size` (sliding window; skips out-of-window KV blocks and fully
  masked causal future blocks, keeping fully-masked rows at zero output), fp32
  accumulates with `input_precision="ieee"`. For decode (`q_len == 1`),
  `triton_gqa_decode` reads K/V heads directly (no KV-head expansion), treats
  causal and non-causal identically (every key is at or before the query),
  applies `window_size` by starting at `max(0, kv_len - 1 - window_size)`, and
  for long key ranges switches to split-K flash decoding (up to 32 splits,
  fp32 partials + combine kernel). Non-causal by default at kernel level,
  blocks pass `self.is_causal` / `self.window_size`; `MultiHeadAttention`
  dispatches to decode when `q_len == 1` and uses prefill otherwise.
  Both kernels also accept `chunk_size`, `chunk_window_size` and `sink_chunks`:
  keys are grouped by `k // chunk_size` using right-bottom aligned query
  positions; a query keeps `k_chunk <= q_chunk`, optionally restricts
  `q_chunk - k_chunk <= chunk_window_size` or `k_chunk < sink_chunks`, and
  composes with token `window_size` and `is_causal`. Out-of-range chunk blocks
  are skipped when `sink_chunks == 0`.
- **HCA / CSA** (`triton_hca_forward` / `triton_csa_forward`): non-causal only;
  latent/compressed dims and head dims are `tl.constexpr`; blocks gate on
  `not use_qk_norm` (and CSA requires `num_kv_heads == num_heads`).
- **MLA** (`triton_mla_forward`): supports `is_causal`; `D_c`, `D_p`, `R_kv` must
  be power-of-two `>= 16` and `D = D_c + D_p` power-of-two; `D_c + D_p >= 16`.
- All kernels fix the online-softmax mask handling so fully-masked tiles never
  produce `NaN` (`p = exp(qk - m_next)` formulation).
- Block wrappers (`MultiHeadAttention`, `MultiHeadAttentionLegacy`) never swallow
  kernel errors: eligibility is decided up front and fallback is explicit.

### Export & Precision

- `torch.export` / FakeTensor: `codon.ops.meta.is_exporting()` and `is_meta()` make
  `parallel_scan`, `linear_recurrence_scan`, `chunk_gated_delta_rule`,
  `chunk_kimi_delta_rule`, and attention blocks fall back to export-safe torch paths.
- `chunk_gated_delta_rule` / `chunk_kimi_delta_rule` / `solve_unit_lower` compute in
  fp64 when inputs are fp64 (not silently downcast to fp32) and disable autocast on
  their accumulation paths; Triton chunk/scan paths accumulate in fp32.
- Compatibility matrix is exercised by `test/test_compat.py` (kernels vs reference,
  constraint rejection, export, block integration, fp64 chunk precision).
