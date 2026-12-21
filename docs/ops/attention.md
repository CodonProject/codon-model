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
    enable_gqa: bool = False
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

---

## KV Cache

`codon.model.cache.KVLayerCache` pre-allocates the key/value buffers and grows
them geometrically (`grow_factor=2.0`, `min_grow=64`), exposing `k`/`v` as
`narrow(...)` views of the logical length. The older implementation concatenated
a fresh tensor on every step, which copies O(seq_len) bytes per layer per token.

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
| Shape | `q_len > 1` (prefill; decode uses the torch path) |
| Features | no `output_attentions`, no dropout, no explicit `attention_mask` |
| Autograd | forward-only kernels — rejected when grad is enabled and an input requires grad |
| Export | not eligible under `is_exporting()` / FakeTensor / meta tensors (falls back to torch) |
| Dims | power-of-two head dims `>= 16`; GQA also requires `num_heads % num_kv_heads == 0` |

Kernel-specific notes:

- **GQA** (`triton_gqa_forward`): supports `is_causal` (right-bottom aligned for
  `q_len != kv_len`), fp32 accumulates with `input_precision="ieee"`; non-causal by
  default at kernel level, blocks pass `self.is_causal`.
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
