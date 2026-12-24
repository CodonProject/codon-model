# Engram Conditional Memory

Implementation of the Engram module from
[Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372)
(DeepSeek-AI, 2026). The paper augments a transformer with a sparse lookup
memory indexed by causal suffix N-grams: instead of paying dense FLOPs to
memorize recurring patterns, the model stores them in large embedding tables and
retrieves them with a hash lookup.

This repository implements the **module**, the **tokenizer compression**
primitive, the **N-gram hashing/indexing primitives**, a synthetic smoke-test
demo, and the production-oriented pieces: **host offload** of the sparse tables,
**all-to-all table sharding** across ranks, **cached-conv streaming inference**,
and the **training pipeline** (sparse row-wise optimizer, 5x table LR, optional
Muon backbone, multi-optimizer checkpoints, packed-document N-gram boundaries).
It does not reproduce the paper's 27B/262B runs.

## What the block computes

For a hidden state `h_t` at position `t` and compressed token ids
`x'_1..x'_t`:

```
g_{t,n} = (x'_{t-n+1}, ..., x'_t)                       suffix n-gram
e_t     = concat_{n in orders, k in heads} E_{n,k}[hash_{n,k}(g_{t,n})]
k_t     = W_K e_t
v_t     = W_V e_t
alpha_t = sigmoid(RMSNorm(h_t)^T RMSNorm(k_t) / sqrt(d))
v~_t    = alpha_t * v_t
Y_t     = SiLU(Conv1D(RMSNorm(v~)))_t + v~_t             depthwise causal conv
h_t     = h_t + Y_t
```

- Hash tables: `len(orders) * num_heads` tables of shape `[table_size, head_dim]`,
  stored as one parameter `[num_tables, table_size, head_dim]` so a lookup is a
  single `F.embedding` with per-table offsets.
- Hashing: deterministic 31-bit multiplicative-XOR hash, one salt per
  `(order, head, position)` plus a per-head finalizer. Indices are identical on
  CPU and CUDA. `build_ngram_indices` is left-padded with `pad_id`, so position
  `t` only depends on tokens `<= t` (causal).
- Gate: dot product of RMS-normalized hidden and key, scaled by
  `sqrt(hidden_size)`, computed in fp32 and multiplied by the memory value.
- Conv: depthwise causal conv (`kernel_size=4`, `dilation=max_order=3`,
  `groups=hidden_size`), left-padded by `(kernel-1)*dilation`.
- Multi-branch: pass hidden states shaped `[num_branches, B, L, D]`; the table
  and `W_V` are shared, each branch has its own `W_K` and gate (the paper calls
  this mHC-style sharing). `num_branches=1` keeps the plain `[B, L, D]` API.

## Files

| File | Contents |
| --- | --- |
| `codon/ops/engram.py` | `build_ngram_indices`, `lookup_ngram_embeddings`, `apply_token_compression`, `make_ngram_salts` |
| `codon/block/engram.py` | `EngramConfig`, `EngramOutput`, `Engram`, `EngramState`, `EngramStepOutput`, `HostPrefetch`, `share_engram_indices` |
| `codon/utils/tokens.py` | `TokenCompression`, `PackedTokenizer.build_token_compression`, `apply_token_compression_to_batch` |
| `codon/optim/row_sparse_adam.py` | `RowSparseAdam`: Adam moments per table row, no dense table gradient/state |
| `codon/pipeline/pretrain.py` | Engram-aware optimizer groups, Muon option, table checkpoints, grad clipping |
| `codon/motif/motif_a1.py` | optional Engram injection after chosen layers |
| `test/test_engram.py` | unit tests (hash, causality, lookup, gradients, branching, shapes) |
| `test/test_engram_distributed.py` | two-process gloo test: sharded == full-table forward/gradients/training/checkpoint |
| `test/test_engram_training.py` | sparse optimizer, document boundaries, chunk/dedup, checkpoints, pretrain integration |
| `test/test_engram_streaming.py` | `forward_step` vs full forward, document boundaries, long sequences, multi-branch |
| `examples/engram_demo.py` | end-to-end synthetic demo |
| `test/benchmarks_engram.py` | hashing / gather / forward / streaming micro-benchmarks |

## Quick start

```python
import torch
from codon.block.engram import Engram, EngramConfig

engram = Engram(EngramConfig(
    vocab_size=129280,
    hidden_size=2560,
    ngram_orders=(2, 3),
    num_heads=8,
    head_dim=80,          # d_mem = 2 * 8 * 80 = 1280
    table_size=2_262_400, # paper value; one table per (order, head)
    conv_kernel=4,
    conv_dilation=3,
))

ids = torch.randint(0, 129280, (2, 16))
h = torch.randn(2, 16, 2560)

out = engram(h, input_ids=ids)
assert out.hidden_states.shape == h.shape
print(out.gate.shape)      # [2, 16]
print(out.indices.shape)   # [2, 16, 16 tables]
print(engram.sparse_parameter_count, engram.dense_parameter_count)
```

`Engram` can be placed directly in a [`Stack`](stack.md): its output exposes an
`.output` alias for `hidden_states`, so no adapter module is needed. The stack
builder can insert Engram after selected decoder layers:

```python
from codon.block import DecoderLayerConfig, EngramConfig, build_decoder_stack

stack = build_decoder_stack(
    DecoderLayerConfig(model_dim=768, num_heads=8, num_kv_heads=4, dropout=0.0),
    num_layers=6,
    engram_config=EngramConfig(
        vocab_size=16064, hidden_size=768, ngram_orders=(2, 3),
        num_heads=8, head_dim=64, table_size=5851,
    ),
    engram_layers=(2,),
)
out = stack(x, input_ids=ids, document_ids=document_ids)  # ids forwarded only to Engram
```

With `zero_init_output=True`, `W_V` and the conv kernel are zero, so the block
is exactly the identity at initialization. This is extra-strict; the paper only
zero-initializes the conv. The default (`zero_init_output=False`,
`conv_zero_init=True`) follows the paper: the conv starts at zero, `W_V` starts
normally, and the tables receive gradients on the very first step. With the
strict identity option, `W_K`, the conv, and the tables receive their first
non-zero gradients one step after `W_V` moves.

## Tokenizer compression

The paper precomputes a many-to-one map `P: V -> V'` over text-equivalent
tokens (NFKC, lowercase, ...), then hashes the compressed ids. `PackedTokenizer`
can build that map from any tokenizer:

```python
from codon.utils.tokens import PackedTokenizer

tok: PackedTokenizer = ...
compression = tok.build_token_compression(use_nfkc=True, lower=True, strip=True)
print(compression.compressed_vocab_size, compression.compression_rate)
print(compression.merges[compression.mapping[1234]])  # group of raw id 1234

engram = Engram(EngramConfig(
    vocab_size=tok.vocab_size,
    hidden_size=768,
    token_compression=compression,
    table_size=262_144,
))
```

The map is derived from the tokenizer's own decoded token texts (each id is
decoded as a raw token, normalized, and grouped). Merge groups are assigned
canonical ids in ascending raw-id order. Special tokens and tokens whose text is
empty or contains a replacement character (`\ufffd`) are kept unique, so partial
UTF-8 byte tokens are never merged into a wrong text class. A `TokenCompression`
can be persisted with `save(path)` / `TokenCompression.load(path)`.

Building the map is a linear pass over the vocabulary and should be done
offline; cache it next to the tokenizer. To map batches in the data pipeline
(once, instead of inside every Engram layer), use
`apply_token_compression_to_batch(batch, compression)`, which accepts a tensor or
a dict such as `{'input_ids': ..., 'labels': ...}`. The paper also shrinks the
backbone embedding and LM head to `compressed_vocab_size`; here the backbone
keeps its raw vocabulary and only the Engram hashing sees the compressed ids
(shrinking the embedding is a separate modeling choice).

The mapping is stored on the module as a **persistent** buffer, so
`state_dict()` round-trips the exact `P` that was used during training. Treat a
changed tokenizer/compression as a new checkpoint namespace anyway (the merged
classes change which rows a text hits).

## Sparse tables: prefetch, host offload, sharding, streaming

`Engram.prefetch_indices(input_ids)` computes the exact indices the forward pass
will use, without touching the table:

```python
indices = engram.prefetch_indices(ids)   # on the token device
# ... a serving engine can start fetching rows from host/remote memory here ...
out = engram(h, indices=indices)
```

`lookup(indices)` is exposed separately, so an engine can substitute a custom
gather with the same semantics.

### Host offload

```python
engram = Engram(config, offload_tables=True).to(device)
```

The table parameter lives in **pinned host memory**; `.to()` / `.cuda()` and
`_apply` skip it on purpose (it is popped around the module traversal). `lookup`
deduplicates the requested rows, gathers on CPU, and copies only the unique rows
to the device asynchronously (non-blocking copy into a reused pinned buffer),
while dense parameters and activations stay on the device. Deduplication matters
in practice: with a 2x/3x N-gram over a packed batch, most consecutive positions
share rows, so the PCIe traffic is far below `B * L * num_headers` fetches. The
paper keeps a 100B-parameter table in host memory this way.

For overlap, prefetch the rows before the layer runs:

```python
memory = engram.prefetch_embeddings(engram.prefetch_indices(ids))
out = engram(h, indices=engram.prefetch_indices(ids), memory=memory)
```

`prefetch_embeddings` returns a `HostPrefetch`; when CUDA is available it issues
the gather on a dedicated CUDA stream and records an event, and
`forward(memory=...)` waits for it. Pass `memory` only for the matching indices.

The host table is a **frozen** `nn.Parameter` (`requires_grad=False`). Gradients
of the lookup *indices* (the "input-gradient" embedding trick) are not
implemented here, so a vanilla optimizer cannot update host-offloaded tables;
train them as a separate embedding process or keep the table on-device. Rows are
read-only at inference.

### All-to-all sharding

```python
engram = Engram(config, shard_group=dist.group.WORLD)
```

Table blocks are **contiguous and may be uneven**:
`start_r = num_tables * r // world_size`, `len_r = start_{r+1} - start_r`, so
`num_tables` does not have to be divisible by the group size. A lookup is two
differentiable all-to-alls:

1. each rank sends rank `r` its index columns for `r`'s block (uneven splits are
   supported), so rank `r` gathers its block for **every** rank's batch;
2. each rank sends every rank back the embeddings for its own rows, and every
   rank assembles the full `[B, L, T*H]` memory in table order.

Because the local block is gathered for all ranks' batches, its gradient has
already accumulated every rank's contribution. Two consequences:

- `test/test_engram_distributed.py` compares the sharded block gradient against
  the **sum of the full-table gradients** of all ranks, sliced at the local
  block, and checks forward/`W_V`/conv parity, `gather_tables()`, uneven blocks
  (9 tables / 2 ranks), and two optimizer steps over gloo CPU processes.
- Under DDP the sharded table gradient is therefore `world_size` times the
  mean-reduced dense gradient. Either keep the tables out of the DDP reducer and
  apply `Engram.prepare_sharded_grads_for_ddp()` (multiplies by `1/world_size`),
  or use a sum-reduction convention for the dense gradients too. `PretrainPipeline`
  calls the helper by default (`ddp_table_grad_scaling=True`) and keeps table
  gradients out of the global dense clip (`engram_clip_norm` clips them
  separately).

`prefetch_embeddings` is not implemented for sharded tables; call
`prefetch_indices` then `lookup` (the lookup itself is the exchange). The
current scheme requires every rank to hold the full index tensor; true
data-parallel sharding would need an index exchange with per-rank rows (listed
as a limitation below).

### Streaming inference (cached conv state)

`forward_step` keeps the convolution and N-gram windows between calls, so a
decode step is O(1) in sequence length instead of re-running the prefix:

```python
state = engram.init_state(batch_size)          # zeros on the right device
for t in range(seq_len):
    step = engram.forward_step(h[:, t], ids[:, t], state)
    h_t = step.hidden_states                   # [D] or [M, D]
    state = step.state                         # EngramState
```

`EngramState` caches the last `(conv_kernel - 1) * conv_dilation` gated rows and
the last `max_order - 1` token ids. Pass `document_ids` to `forward` /
`forward_step` to reset the N-gram window at packed-document boundaries (the
cached window becomes left padding, exactly like a fresh sequence). The cached
tensors are detached, so build them inside `torch.no_grad()` for inference;
`forward_step` itself is autograd-safe for a single step. Multi-branch models use
`hidden_states` shaped `[M, D]` and return `[M, D]`. Teacher-forced training can
still use the full `forward`.

## Training integration

The paper trains the sparse embedding with Adam at 5x the backbone LR and weight
decay 0, and the backbone with Muon. `PretrainPipeline` implements this split:

```python
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline

config = PretrainConfig(
    learning_rate=3e-4,
    enable_engram_optimizer=True,   # separate `engram_tables` optimizer
    engram_lr_multiplier=5.0,       # paper: 5x backbone LR
    engram_weight_decay=0.0,
    use_muon=True,                  # optional; paper uses Muon for the backbone
    engram_clip_norm=None,          # optional separate table-gradient clip
    ddp_table_grad_scaling=True,    # 1/world_size when the tables are sharded
)
pipeline = PretrainPipeline(model, tokenizer, config)
```

What the pipeline does differently for Engram:

- It finds every `Engram` module and passes `[i].tables` to a **`RowSparseAdam`**
  (`codon/optim/row_sparse_adam.py`) at `5x` LR. This keeps Adam moments per
  touched row instead of materializing a dense table gradient and two dense
  moment tensors (for the paper's 5.7B table: ~68 GB fp32 otherwise).
  Engram modules are switched to `sparse_grad=True` automatically when the
  optimizer split is enabled.
- The table is removed from `backbone` (and from Muon, if enabled). Dense
  gradients are clipped globally; the table is clipped separately only when
  `engram_clip_norm` is set (sparse gradients are clipped by their `values()`
  norm).
- If `use_muon=True`, 2D/4D backbone matrices that are not the embedding or the
  output head go to `codon.optim.Muon`; embeddings, norms and 1D parameters stay
  on AdamW. The checkpoint stores **all** optimizer and scheduler states.
- Checkpoints save `model.state_dict()` (tables excluded, since their shard shape
  depends on world size), every optimizer/scheduler, and an `engram` section with
  rank-0 full tables plus table shape/world-size metadata. Loading slices or
  broadcasts the full tables back, so a checkpoint can be resumed with a
  different world size.
- If the model's `forward` has a `document_ids` parameter (e.g. `MotifA1`), the
  pipeline derives one id per document from the EOS token
  (`derive_engram_doc_ids=True`, default). Packed documents then reset the Engram
  n-gram window at their start, so no n-gram crosses a document boundary.
  Explicit `document_ids` from a custom `batch_builder` are kept.
- `engram_lr_schedule='constant'` keeps the table group at 5x LR after a short
  warmup instead of annealing it with the backbone cosine schedule; the default
  is `'cosine'`.
- `compile_step=True` is compatible with sparse table gradients: `tables.grad`
  stays sparse COO after `torch.compile` (a `sparse_coo_tensor` graph break is
  expected but harmless).

If you are not using `PretrainPipeline`, `engram.engram_parameter_groups()` and
`engram.embedding_parameters()` are the small building blocks:

```python
optimizers = {
    'backbone': build_adamw(backbone_params, lr=lr),
    'engram_tables': RowSparseAdam(engram.embedding_parameters(), lr=lr * 5, weight_decay=0.0),
}
```

To avoid recomputing the same hash indices when Engram is inserted at several
layers, compute them once and share them:

```python
indices = share_engram_indices([engram_2, engram_15], input_ids, document_ids=doc_ids)
x = engram_2(x, indices=indices).hidden_states
...
x = engram_15(x, indices=indices).hidden_states
```

`share_engram_indices` verifies that all passed Engrams use the same hashing
configuration (orders, heads, table size, hash seed, pad id, and token map
digest) and raises `ValueError` otherwise.

Insert the block at a subset of layers (the paper uses layers 2 and 15 in a
30-block backbone). `MotifA1` already supports this:

```python
model = MotifA1(..., engram_layers=[2, 15], engram_config=engram_config)
# doc boundaries (packed sequences):
logits = model(input_ids, document_ids=document_ids)
```

Other knobs:

- `memory_chunk_size=N` splits the `[B, L, T*H]` memory lookup/conv into chunks
  to lower the activation peak; chunked and full paths are numerically
  equivalent.
- `dedup_lookup=True` deduplicates identical `(B, L)` rows before gather and
  scatters back; useful when many positions hit the same table row.
- `sparse_grad=True` (implied by the pipeline) emits a 3D sparse COO table
  gradient; `RowSparseAdam` consumes it directly.

### Activation offload (training)

For memory-constrained training, the block can offload the activations it saves
for backward to host memory:

```python
config = EngramConfig(..., activation_offload=True)
```

When `activation_offload=True`, `Engram.forward` wraps the lookup,
`_memory_path` and `_causal_conv` compute (both chunked and full paths) in
`torch.autograd.graph.saved_tensors_hooks`. A saved tensor is offloaded when it
lives on CUDA, is not a module parameter or a view into parameter storage, and
is at least `activation_offload_min_bytes` bytes (default 1 MiB; set `0` to
offload every eligible tensor). The copy to a pinned host tensor runs
asynchronously on a private CUDA stream (`record_stream` protects the source
storage), and the backward unpack copies the tensor back to its original device.
Parameters stay on the accelerator. The forward output is unchanged; the hooks
only affect saved-for-backward tensors.

The flag is a no-op on CPU, outside grad mode, and for `forward_step` (the
streaming inference path). `offload_tables` is independent: host-offloaded
tables remain frozen, and activation offload only moves the activations produced
by the block. Offloading trades PCIe bandwidth and host RAM for accelerator
memory; in a synthetic `B=4, L=512, D=512` Engram step on an RTX 5070, the CUDA
peak allocated memory fell from 123.4 MiB to 104.5 MiB while step time rose
from 3.5 ms to 10.7 ms (60 saved tensors above the default threshold). Use
`activation_offload_min_bytes` to trade fewer, larger copies against more memory.
The hooks work with `torch.compile` in the tested torch 2.13 environment.

## Tests

```bash
python -m pytest test/test_engram.py -q
python -m pytest test/test_engram_distributed.py -q   # 2 gloo CPU processes
python -m pytest test/test_engram_training.py -q
python -m pytest test/test_engram_streaming.py -q
python -m pytest test/test_engram_offload.py -q
# all together: 74 tests (70 single-process + 4 distributed)
```

`test/test_engram.py` covers: tokenizer compression merge groups, hash
determinism/range/reference implementation, causality (changing a future token
cannot change an earlier prefix), manual lookup against `tables[idx]`, identity
initialization, gradient flow (including zero rows and the zero-init
delayed-gradient behavior), multi-branch sharing, prefetch/forward equivalence,
host offload (tables stay on CPU across `.to()`, frozen gradients, pinned gather
matches on-device gather), short sequences, config validation, and training
(20 AdamW steps update the table, `W_K`, `W_V`, conv and norms, and reduce the
loss; tables get a nonzero gradient on the first step when
`zero_init_output=False`; `embedding_parameters` / `engram_parameter_groups`
expose the paper's 5x-LR/zero-WD table group).

`test/test_engram_streaming.py` checks `forward_step` against a full forward
(single- and multi-branch), `[B, 1]` inputs, packed-document resets, `L=1`, and a
200-token single-sequence decode.

`test/test_engram_distributed.py` spawns two ranks over gloo/TCP: it compares a
sharded Engram against a single-process full-table Engram for forward output,
`W_V`/conv gradients, per-shard table gradients (summed over both ranks' batches,
since ids are routed by table block), and `gather_tables()`. It then runs two
optimizer steps: dense gradients are summed across ranks, table shards already
receive the summed gradient through the backward all-to-all, and the result must
equal a single-process model trained on the concatenated batches with a summed
loss. It also imports a table gathered from two ranks into a one-rank model
(world-size change), and checks that `prepare_sharded_grads_for_ddp()` rescales
the summed table gradient by `1/world_size`. On Windows it uses `spawn` (the
file is import-safe), so run it under `python -m pytest` or
`python test/test_engram_distributed.py`.

`test/test_engram_training.py` covers the training path end to end:
`RowSparseAdam` against AdamW on dense and sparse gradients, optimizer
state-dict resume, document-boundary N-gram reset, chunked/dedup equivalence,
index sharing, table export/import and checkpoint metadata, sparse vs dense
table gradients, `PretrainPipeline` optimizer groups/clipping/resume,
`MotifA1` injection, the Muon option, and that a short Engram training run
reduces the loss.

`test/test_engram_offload.py` covers activation-offload config validation and
CPU/threshold no-ops, and (on CUDA) forward/backward parity with the resident
path for dense, chunked multi-branch, host-offloaded-table and sparse-table-grad
configurations, plus checks that saved tensors are routed through the offload
stream.

## Benchmarks

```bash
python test/benchmarks_engram.py --device cuda --batch 8 --seq 512
```

The script times vectorized hashing (int64 and int32 indices), device vs.
host-offloaded gather (dedup on/off, unique-row ratio), checkpoint meta vs. local
shard, forward/backward and CUDA peak memory, streaming `forward_step`, and the
chunked path, so regressions in the serving path are easy to spot. CPU numbers
are dominated by the tiny kernels but still useful for relative comparisons.
Sharded lookups need a process group, so benchmark them with the distributed
test or a small script that spawns gloo ranks.

The `[1, 1, num_tables]` modulus tensor used by the hashing kernel is cached per
`(table_sizes, device)`, so an Engram forward no longer issues a blocking
`torch.as_tensor(..., device='cuda')` host-to-device copy per layer per step.
That copy drains the device stream: on an A1 8L/1024-token step with four Engram
layers it produced a multi-second `as_tensor` bucket in the profile, and removing
it took the step from 2787 ms to 2574 ms (-7.6%). The cache is bounded (8
entries); see `test/test_block_optimizations.py` for the regression test.

## Synthetic demo

```bash
python examples/engram_demo.py --steps 300 --pairs 2000
python examples/engram_demo.py --steps 300 --pairs 2000 --no-engram
```

The task is a key-value association: `[BOS, filler x5, TOPIC, QUERY] ->
ANSWER` over 2000 pairs, with a 2-layer causal transformer at `d=96` on an RTX
5070. Results at 300 steps:

| model | val acc | val loss |
| --- | --- | --- |
| baseline | 0.965 | 0.4016 |
| + Engram (layer 1) | **0.983** | **0.2680** |

The demo is a smoke test, not a benchmark: both models eventually memorize the
table, and Engram's sparse table (1.57M rows) is not counted as active compute.
The demo uses `zero_init_output=False, conv_zero_init=False` so the conv and
`W_V` co-adapt from step one; the library defaults are the paper's
conv-zero-init and normal `W_V`. The paper's gains come from large-scale
language modeling, where the N-gram memory covers a long tail of patterns; see
the paper for the 27B comparisons.

## Fidelity and limitations

- **Faithful**: suffix N-gram extraction, multiplicative-XOR hashing, K heads
  per order, shared embedding `W_V` / per-branch `W_K`, gate with RMSNorms,
  depthwise causal conv with zero init, 5x LR embedding group, optional tokenizer
  compression, host-resident tables with prefetch and content-aware dedup,
  all-to-all table sharding with uneven blocks and gradient routing, cached-conv
  streaming, sparse table optimizer with per-row Adam moments, per-rank
  checkpoint shards, multi-optimizer checkpoints and an optional Muon backbone.
- **Simplified**: one uniform prime `table_size` for all heads (the paper allows
  per-table primes); hashing salts are not byte-compatible with the paper's
  implementation; multi-branch is a generic `[M, B, L, D]` interface rather than
  a full mHC layer; host-offloaded tables are frozen (no embedding
  input-gradient path), so they are read-only at inference and cannot be trained
  by a vanilla optimizer; sharded lookups require every rank to hold the full
  index tensor (a data-parallel batch needs an index exchange with per-rank rows),
  uneven blocks use `num_tables * r // world_size`, and `prefetch_embeddings` is
  not implemented for sharded tables; sharding is tested with gloo on CPU (NCCL
  is supported by the same code path but untested here); streaming caches are
  detached and intended for inference; the backbone keeps the raw vocabulary
  (the embedding/LM head are not shrunk to `compressed_vocab_size`).
- **Performance notes**: `RowSparseAdam` stores moments in page tensors
  (`row_ids` + `[S, H]` moments) and updates only the hit rows; `state_dtype`
  halves optimizer-state memory at fp16/bf16. For very large hit counts a Triton
  or FBGEMM sparse optimizer is still faster. The host-offload training path
  remains inference-only (frozen table); activation offload is supported for
  training and works with either table placement. The `PretrainPipeline` sharded + DDP
  path rescales table gradients by `1/world` after backward (one of the two
  correct conventions documented above).
- **Not included**: the 27B/40B training recipe, the Engram-27B comparison
  training runs, and the paper's pretraining data pipeline.
