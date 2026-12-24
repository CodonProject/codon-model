'''
Engram conditional memory block.

Reference: "Conditional Memory via Scalable Lookup" (arXiv:2601.07372).

The block augments a transformer hidden state ``h_t`` with a sparse-parameter
lookup memory built from causal suffix N-grams:

    e_t   = concat_{n,k} E_{n,k}[hash_{n,k}(x_{t-n+1..t})]        (d_mem)
    k_t   = W_K e_t,   v_t = W_V e_t
    alpha = sigmoid(RMSNorm(h_t)^T RMSNorm(k_t) / sqrt(d))
    v~_t  = alpha * v_t
    Y_t   = SiLU(Conv1D(RMSNorm(v~)))_t + v~_t
    H     <- H + Y

Inference modes
---------------
- ``shard_group``: the lookup tables are tensor-parallel across the ranks of a
  ``torch.distributed`` group. Every rank keeps its own contiguous block of the
  ``num_tables`` tables and receives the hash-index requests of the other ranks
  with an all-to-all; the gathered embeddings are all-to-all'ed back. Both
  directions are differentiable (custom autograd Function), so the sparse table
  receives gradients on the rank that owns it. The dense parameters (``W_K``,
  ``W_V``, norms, conv) remain replicated/sharded by the outer model.
- ``offload_tables``: the table shard lives in host CPU memory (pinned when
  CUDA is available) and only the rows touched by the current batch are copied
  to the accelerator. The table is a frozen parameter (``requires_grad=False``)
  in this mode: this is the paper's host-offloaded 100B-style table, intended
  for inference / frozen memory. ``prefetch_embeddings`` performs the CPU
  gather and the H2D copy on a dedicated CUDA stream, returning a
  :class:`HostPrefetch` that ``forward`` waits on.
- ``forward_step`` streams one token at a time using :class:`EngramState`, which
  caches the last ``(conv_kernel - 1) * conv_dilation`` gated values and the last
  ``max_order - 1`` token ids. This removes the need to re-run the conv over the
  whole sequence during decoding.
'''

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from codon.base import BasicModel
from codon.block.norm import RMSNorm
from codon.config import configclass
from codon.ops.engram import (
    apply_token_compression,
    build_ngram_indices,
    lookup_ngram_embeddings,
    make_ngram_salts,
)

__all__ = [
    'EngramConfig',
    'EngramOutput',
    'EngramState',
    'EngramStepOutput',
    'HostPrefetch',
    'Engram',
    'share_engram_indices',
]


_COMPILED_HASH = None


def _compiled_ngram_indices():
    '''Lazily wraps ``build_ngram_indices`` in ``torch.compile``.'''
    global _COMPILED_HASH
    if _COMPILED_HASH is None:
        _COMPILED_HASH = torch.compile(build_ngram_indices)
    return _COMPILED_HASH


class _AllToAllSplit(torch.autograd.Function):
    '''Differentiable ``dist.all_to_all_single`` with explicit split sizes.

    Used to hand each rank the lookups for its own table block (and to send the
    embeddings back). Local table-block gradients arrive already summed over
    the receiving ranks; the reverse pass only has to route them.
    '''

    @staticmethod
    def forward(ctx, x, in_splits, out_splits, group):
        ctx.in_splits = list(in_splits)
        ctx.out_splits = list(out_splits)
        ctx.group = group
        received = torch.empty(sum(out_splits), dtype=x.dtype, device=x.device)
        dist.all_to_all_single(
            received, x.contiguous(), ctx.out_splits, ctx.in_splits, group=group
        )
        return received

    @staticmethod
    def backward(ctx, grad):
        received = torch.empty(
            sum(ctx.in_splits), dtype=grad.dtype, device=grad.device
        )
        dist.all_to_all_single(
            received, grad.contiguous(), ctx.in_splits, ctx.out_splits,
            group=ctx.group,
        )
        return received, None, None, None


class _SparseTableGather(torch.autograd.Function):
    '''Lookup that emits a sparse COO gradient touching only gathered rows.

    The table parameter stays ``[num_tables, table_size, head_dim]``; the
    backward pass aggregates duplicate requests and returns a sparse tensor
    whose only non-zeros are the rows that were actually read. Optimizers such
    as :class:`~codon.optim.row_sparse_adam.RowSparseAdam` can then update only
    those rows instead of materializing a dense ``table_size``-sized gradient.
    '''

    @staticmethod
    def forward(ctx, table, flat_rows):
        ctx.save_for_backward(flat_rows)
        ctx.table_shape = tuple(table.shape)
        shape = table.shape
        ctx.rows = shape[1]
        ctx.head_dim = shape[2]
        return table.reshape(-1, shape[2]).index_select(0, flat_rows)

    @staticmethod
    def backward(ctx, grad_out):
        (flat_rows,) = ctx.saved_tensors
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        unique, inverse = torch.unique(flat_rows, return_inverse=True)
        values = grad_out.new_zeros((unique.numel(), ctx.head_dim))
        values.index_add_(0, inverse, grad_out)
        table_idx = torch.div(unique, ctx.rows, rounding_mode='floor')
        row_idx = unique - table_idx * ctx.rows
        # Hybrid sparse COO: sparse dims (table, row) and one dense dim
        # (head_dim). Values are stored as ``[nnz_rows, head_dim]`` so the
        # gradient has nnz_rows entries instead of nnz_rows * head_dim,
        # which keeps coalesce/sort work proportional to touched rows.
        # unique() is sorted, so the coordinates are already canonical.
        coords = torch.stack([table_idx, row_idx], dim=0)
        grad = torch.sparse_coo_tensor(
            coords, values, ctx.table_shape,
            dtype=grad_out.dtype, device=grad_out.device,
            check_invariants=False,
            is_coalesced=True,
        )
        return grad, None


@dataclass
class HostPrefetch:
    '''Result of :meth:`Engram.prefetch_embeddings`.'''

    embeddings: torch.Tensor
    event: Optional[torch.cuda.Event] = None

    def wait(self, stream=None) -> torch.Tensor:
        '''Makes the current stream wait for the H2D copy, then returns rows.'''
        if self.event is not None:
            self.event.wait(stream)
        return self.embeddings


@dataclass
class _OffloadedActivation:
    '''Pinned host copy of a saved activation plus its completion event.'''

    host: torch.Tensor
    device: torch.device
    event: torch.cuda.Event


@dataclass
class EngramState:
    '''Streaming-decode state for :meth:`Engram.forward_step`.

    Attributes:
        conv_v: ``[num_branches, B, (conv_kernel - 1) * conv_dilation, D]``
            cache of the gated values entering the depthwise conv.
        past_ids: ``[B, max_order - 1]`` recent token ids (compressed space);
            the next step concatenates the new id on the right.
        doc_id: Optional ``[B]`` id of the document currently being decoded.
            When ``forward_step`` receives a different document id, the N-gram
            window and conv cache are reset for that batch element, matching
            the packed-sequence boundary rule of ``build_ngram_indices``.
    '''
    conv_v: torch.Tensor
    past_ids: torch.Tensor
    doc_id: Optional[torch.Tensor] = None


@dataclass
class EngramStepOutput:
    hidden_states: torch.Tensor
    state: EngramState
    gate: torch.Tensor


@configclass
class EngramConfig:
    '''
    Configuration for :class:`Engram`.

    Args:
        vocab_size: Raw tokenizer vocabulary size (before compression).
        hidden_size: Transformer hidden size ``d``.
        ngram_orders: Suffix N-gram orders. Paper: ``(2, 3)``; order 1 is
            allowed but rarely useful.
        num_heads: Independent hash heads per order (paper: K=8).
        head_dim: Dimension of each head's embedding row; ``d_mem`` becomes
            ``len(ngram_orders) * num_heads * head_dim`` (paper: 1280).
        table_size: Number of rows per hash table. Use a prime for best
            distribution. One shared size keeps the gather a single
            ``F.embedding`` call.
        token_compression: Optional ``TokenCompression`` from
            ``PackedTokenizer.build_token_compression``. When provided, the
            raw ids are remapped to ``compressed_vocab_size`` before hashing.
        conv_kernel: Depthwise causal conv kernel size (paper: 4).
        conv_dilation: Conv dilation; paper uses ``max(ngram_orders)`` (3).
        num_branches: Number of hidden streams sharing the memory (mHC style).
        pad_id: Id used for causal left padding of short N-grams.
        hash_seed: Seed for the per-(order, head, position) salts.
        gate_bias_init: Initial gate bias (before sigmoid).
        zero_init_output: Opt-in strict identity initialization: zero-init
            ``W_V`` *and* the conv kernel so the block is exactly the identity
            at initialization. Paper-faithful training leaves this False (the
            conv is still zero-initialized through ``conv_zero_init``), which
            avoids the one-step delay in the memory gradient.
        conv_zero_init: Zero-initialize the depthwise conv kernel (paper
            default). The gate/value path is active immediately, only the
            conv branch starts at zero.
        sparse_grad: If True, the table lookup returns a sparse COO gradient
            (touched rows only) instead of a dense ``[num_tables, table_size,
            head_dim]`` gradient. Pair with :class:`RowSparseAdam` or another
            optimizer that understands sparse table gradients.
        dedup_lookup: Deduplicate repeated table rows before gathering. Helps
            when many positions share N-grams (or when batch rows repeat), at
            the cost of one ``torch.unique`` per lookup.
        index_dtype: Dtype of the hash index tensor: ``'int64'`` (default) or
            ``'int32'``. ``int32`` halves index bandwidth for the lookup,
            sharded all-to-all messages and offload gathers; safe while the
            flattened table row id fits in int32 (the Engram-27B geometry does).
        compile_hash: If True, run ``build_ngram_indices`` through
            ``torch.compile`` on first use. Opt-in: the first call pays the
            compilation cost, later calls avoid per-kernel launch overhead.
        memory_chunk_size: Optional chunk size (in sequence positions) for the
            gate/value path. Chunking bounds the peak ``[B, L, T * head_dim]``
            lookup buffer; the conv and residual add still run on the full
            sequence.
        offload_dedup: Deduplicate host-offload gathers. A sample-based
            heuristic skips the unique/inverse pair when rows are almost all
            distinct (random N-grams), where deduplication loses.
        offload_dedup_min_reuse: Minimum sampled reuse rate (0-1) required
            before an offload gather deduplicates.
        auto_prefetch: If True, a stacked model (e.g. ``MotifA1``) may issue
            ``prefetch_embeddings`` for this offloaded Engram before the layer
            stack runs, overlapping CPU->GPU copies with earlier layers.
        activation_offload: If True, activations saved for backward during
            ``forward`` (the lookup memory and intermediate hidden states) are
            copied to pinned host memory on a private CUDA stream and copied
            back to the device when the backward pass unpacks them. This
            trades PCIe bandwidth and host RAM for lower accelerator memory.
            Module parameters are never offloaded. No-op on CPU, outside grad
            mode, or for tensors below ``activation_offload_min_bytes``.
        activation_offload_min_bytes: Minimum size (bytes) of a saved tensor
            to offload when ``activation_offload=True``. Default 1 MiB; set
            to 0 to offload every eligible tensor.
        head_init_std: Normal std for the lookup table rows.
        norm_eps: RMSNorm epsilon.

    The intended Engram-27B geometry is
    ``vocab_size=129280, hidden_size=2560, ngram_orders=(2,3), num_heads=8,
    head_dim=80, table_size=2262400`` with ``token_compression`` enabled.
    '''

    vocab_size: int
    hidden_size: int
    ngram_orders: Sequence[int] = (2, 3)
    num_heads: int = 8
    head_dim: int = 80
    table_size: int = 262_144
    token_compression: Optional[object] = None
    conv_kernel: int = 4
    conv_dilation: int = 3
    num_branches: int = 1
    pad_id: int = 0
    hash_seed: int = 0
    gate_bias_init: float = 0.0
    zero_init_output: bool = False
    conv_zero_init: bool = True
    sparse_grad: bool = False
    dedup_lookup: bool = False
    index_dtype: str = 'int64'
    compile_hash: bool = False
    memory_chunk_size: Optional[int] = None
    offload_dedup: bool = True
    offload_dedup_min_reuse: float = 0.05
    auto_prefetch: bool = False
    activation_offload: bool = False
    activation_offload_min_bytes: int = 1 << 20
    head_init_std: float = 0.02
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        for key in ('vocab_size', 'hidden_size'):
            if key not in self._data:
                raise ValueError(f"[Schema Error] Required config key '{key}' is missing.")
        self.vocab_size = int(self.vocab_size)
        self.hidden_size = int(self.hidden_size)
        self.ngram_orders = tuple(sorted(int(n) for n in self.ngram_orders))
        self.num_heads = int(self.num_heads)
        self.head_dim = int(self.head_dim)
        self.table_size = int(self.table_size)
        self.token_compression = self.token_compression
        self.conv_kernel = int(self.conv_kernel)
        self.conv_dilation = int(self.conv_dilation)
        self.num_branches = int(self.num_branches)
        self.pad_id = int(self.pad_id)
        self.hash_seed = int(self.hash_seed)
        self.gate_bias_init = float(self.gate_bias_init)
        self.zero_init_output = bool(self.zero_init_output)
        self.conv_zero_init = bool(self.conv_zero_init)
        self.sparse_grad = bool(self.sparse_grad)
        self.dedup_lookup = bool(self.dedup_lookup)
        self.index_dtype = str(self.index_dtype)
        self.compile_hash = bool(self.compile_hash)
        self.memory_chunk_size = None if self.memory_chunk_size is None else int(self.memory_chunk_size)
        self.offload_dedup = bool(self.offload_dedup)
        self.offload_dedup_min_reuse = float(self.offload_dedup_min_reuse)
        self.auto_prefetch = bool(self.auto_prefetch)
        self.activation_offload = bool(self.activation_offload)
        self.activation_offload_min_bytes = int(self.activation_offload_min_bytes)
        self.head_init_std = float(self.head_init_std)
        self.norm_eps = float(self.norm_eps)
        self._validate()
        self.validate()

    def _validate(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f'vocab_size must be positive, got {self.vocab_size}')
        if self.hidden_size <= 0:
            raise ValueError(f'hidden_size must be positive, got {self.hidden_size}')
        if not self.ngram_orders:
            raise ValueError('ngram_orders must not be empty')
        if self.ngram_orders[0] <= 0:
            raise ValueError(f'ngram_orders must be positive, got {self.ngram_orders}')
        if len(set(self.ngram_orders)) != len(self.ngram_orders):
            raise ValueError(f'ngram_orders must be unique, got {self.ngram_orders}')
        if self.num_heads <= 0:
            raise ValueError(f'num_heads must be positive, got {self.num_heads}')
        if self.head_dim <= 0:
            raise ValueError(f'head_dim must be positive, got {self.head_dim}')
        if self.table_size <= 0:
            raise ValueError(f'table_size must be positive, got {self.table_size}')
        if self.index_dtype not in ('int64', 'int32'):
            raise ValueError(
                f"index_dtype must be 'int64' or 'int32', got {self.index_dtype!r}"
            )
        if self.memory_chunk_size is not None and self.memory_chunk_size <= 0:
            raise ValueError(
                f'memory_chunk_size must be positive, got {self.memory_chunk_size}'
            )
        if self.conv_kernel <= 0:
            raise ValueError(f'conv_kernel must be positive, got {self.conv_kernel}')
        if self.conv_dilation <= 0:
            raise ValueError(f'conv_dilation must be positive, got {self.conv_dilation}')
        if self.num_branches <= 0:
            raise ValueError(f'num_branches must be positive, got {self.num_branches}')
        if self.activation_offload_min_bytes < 0:
            raise ValueError(
                'activation_offload_min_bytes must be non-negative, got '
                f'{self.activation_offload_min_bytes}'
            )
        if self.token_compression is not None:
            mapping = self.token_compression.mapping
            if mapping.numel() != self.vocab_size:
                raise ValueError(
                    f'token_compression mapping has {mapping.numel()} entries, '
                    f'expected vocab_size={self.vocab_size}'
                )
            if self.token_compression.compressed_vocab_size <= 0:
                raise ValueError('token_compression.compressed_vocab_size must be positive')

    @property
    def num_tables(self) -> int:
        return len(self.ngram_orders) * self.num_heads

    @property
    def d_mem(self) -> int:
        return self.num_tables * self.head_dim

    @property
    def max_order(self) -> int:
        return max(self.ngram_orders)

    @property
    def compressed_vocab_size(self) -> int:
        if self.token_compression is None:
            return self.vocab_size
        return self.token_compression.compressed_vocab_size

    @property
    def hash_index_dtype(self) -> torch.dtype:
        return torch.int64 if self.index_dtype == 'int64' else torch.int32

    def __repr__(self) -> str:
        return (
            f'EngramConfig(vocab_size={self.vocab_size}, '
            f'hidden_size={self.hidden_size}, '
            f'compressed_vocab_size={self.compressed_vocab_size}, '
            f'orders={self.ngram_orders}, heads={self.num_heads}, '
            f'head_dim={self.head_dim}, d_mem={self.d_mem}, '
            f'tables={self.num_tables}, table_size={self.table_size}, '
            f'branches={self.num_branches})'
        )


@dataclass
class EngramOutput:
    '''
    Output of :class:`Engram`.

    Attributes:
        hidden_states: ``[B, L, D]`` (or ``[M, B, L, D]`` for multi-branch).
        gate: Sigmoid gate values ``[B, L]`` (or ``[M, B, L]``); useful for
            inspecting which positions rely on memory.
        indices: Hash indices ``[B, L, num_tables]`` used by the lookup.
    '''
    hidden_states: torch.Tensor
    gate: torch.Tensor
    indices: torch.Tensor

    @property
    def output(self) -> torch.Tensor:
        '''Alias for ``hidden_states`` so :class:`codon.block.Stack` can consume Engram directly.'''
        return self.hidden_states


class Engram(BasicModel):
    '''
    Engram conditional memory block.

    Args:
        config: An :class:`EngramConfig` instance.
        shard_group: Optional ``torch.distributed`` process group. When given
            and its world size is greater than one, the lookup tables are split
            evenly (contiguous table blocks) across the ranks and lookups use
            all-to-all collectives. ``config.num_tables`` must be divisible by
            the world size.
        offload_tables: Keep the (local) table shard in host memory and gather
            only the requested rows per step. The table is frozen; this mode is
            for inference / frozen memory.
    '''

    def __init__(
        self,
        config: EngramConfig,
        shard_group=None,
        offload_tables: bool = False,
    ):
        super().__init__()
        self.config = config
        self.orders = config.ngram_orders
        self.num_tables = config.num_tables
        self.d_mem = config.d_mem
        self.head_dim = config.head_dim
        self.table_size = config.table_size
        self.hidden_size = config.hidden_size
        self.num_branches = config.num_branches
        self.scale = config.hidden_size ** -0.5

        self._offload = bool(offload_tables)
        self._activation_offload_streams = {}
        self._activation_offload_count = 0
        self._shard_group = shard_group
        self.world_size = 1
        self.rank = 0
        if shard_group is not None:
            world = dist.get_world_size(group=shard_group)
            rank = dist.get_rank(group=shard_group)
            if world > 1:
                self.world_size = world
                self.rank = rank
        # Contiguous table blocks, as even as possible: ``num_tables`` does not
        # have to be divisible by the world size. Block offsets/lengths are
        # shared by every rank so the lookup can reassemble the full memory.
        self._block_starts = [
            (self.num_tables * r) // self.world_size
            for r in range(self.world_size)
        ]
        self._block_lens = [
            (self.num_tables * (r + 1)) // self.world_size - self._block_starts[r]
            for r in range(self.world_size)
        ]
        self._local_start = self._block_starts[self.rank]
        self._local_num_tables = self._block_lens[self.rank]

        # Lookup tables: [table, row, head_dim] on this rank.
        if self._offload:
            pin = torch.cuda.is_available()
            host_tables = torch.empty(
                self._local_num_tables, self.table_size, self.head_dim,
                pin_memory=pin,
            )
            nn.init.normal_(host_tables, std=config.head_init_std)
            self.tables = nn.Parameter(host_tables, requires_grad=False)
            self._host_offsets = (
                torch.arange(self._local_num_tables, dtype=torch.long) * self.table_size
            )
            self._prefetch_stream = None
            self._pin_buffer = None
        else:
            self.tables = nn.Parameter(
                torch.empty(self._local_num_tables, self.table_size, self.head_dim)
            )
            nn.init.normal_(self.tables, std=config.head_init_std)

        # Table offsets for one fused F.embedding gather. Non-persistent: the
        # table shape is already in state_dict.
        self.register_buffer(
            '_table_offsets',
            torch.arange(self._local_num_tables, dtype=torch.long) * self.table_size,
            persistent=False,
        )

        # Salts are integer constants used only for hashing. They are buffers
        # so ``.to(device)`` moves them with the module, but they are excluded
        # from checkpoints and rebuilt from ``hash_seed``.
        salts, finals = make_ngram_salts(
            len(self.orders), config.num_heads, config.max_order, seed=config.hash_seed
        )
        self.register_buffer('_salts', salts, persistent=False)
        self.register_buffer('_finals', finals, persistent=False)

        if config.token_compression is not None:
            mapping = config.token_compression.mapping.detach().to(torch.long).cpu()
            # Persistent: resuming from a checkpoint must restore the exact
            # token map even if the tokenizer artifacts are not next to it.
            self.register_buffer('token_map', mapping, persistent=True)
            self._has_token_map = True
        else:
            self.register_buffer('token_map', torch.empty(0, dtype=torch.long), persistent=True)
            self._has_token_map = False

        self.w_k = nn.ModuleList([
            nn.Linear(self.d_mem, config.hidden_size, bias=False)
            for _ in range(config.num_branches)
        ])
        self.w_v = nn.Linear(self.d_mem, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.k_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.conv_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.conv = nn.Conv1d(
            config.hidden_size,
            config.hidden_size,
            kernel_size=config.conv_kernel,
            dilation=config.conv_dilation,
            groups=config.hidden_size,
            bias=False,
        )
        self.gate_bias = nn.Parameter(torch.full((config.num_branches,), config.gate_bias_init))
        self._conv_pad = (config.conv_kernel - 1) * config.conv_dilation

        self._init_weights()

    def _init_weights(self) -> None:
        for w_k in self.w_k:
            nn.init.normal_(w_k.weight, std=0.02)
        if self.config.zero_init_output:
            nn.init.zeros_(self.w_v.weight)
        else:
            nn.init.normal_(self.w_v.weight, std=0.02)
        # Paper-faithful: the conv branch starts at zero; W_V is not zeroed
        # unless the caller explicitly asks for strict identity init.
        if self.config.conv_zero_init or self.config.zero_init_output:
            nn.init.zeros_(self.conv.weight)

    def _apply(self, fn, recurse=True):
        # ``.to()`` / ``.float()`` must not move an offloaded table off the host.
        if not self._offload or 'tables' not in self._parameters:
            return super()._apply(fn, recurse=recurse)
        tables = self._parameters.pop('tables')
        try:
            out = super()._apply(fn, recurse=recurse)
        finally:
            self._parameters['tables'] = tables
        return out

    # ------------------------------------------------------------------ utils
    @property
    def global_num_tables(self) -> int:
        return self.num_tables

    @property
    def local_num_tables(self) -> int:
        return self._local_num_tables

    @property
    def is_sharded(self) -> bool:
        return self.world_size > 1

    @property
    def is_offloaded(self) -> bool:
        return self._offload

    def apply_token_map(self, input_ids: torch.Tensor) -> torch.Tensor:
        '''Applies the tokenizer compression map (a no-op when disabled).'''
        if self._has_token_map:
            return apply_token_compression(input_ids, self.token_map)
        return input_ids

    def prefetch_indices(
        self,
        input_ids: torch.Tensor,
        compressed: bool = False,
        document_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        '''
        Computes the hash indices used by the lookup, without touching tables.

        This is the hook for host-side/remote memory prefetching: an inference
        engine can compute indices one layer ahead and asynchronously fetch the
        rows while the backbone runs.

        Args:
            input_ids: int64 ``[B, L]`` raw token ids.
            compressed: Set True when ``input_ids`` are already compressed, to
                avoid applying the mapping twice.
            document_ids: Optional ``[B, L]`` segment ids; resets the N-gram
                window at every packed-document boundary.
        '''
        ids = self.apply_token_map(input_ids) if not compressed else input_ids
        builder = (
            _compiled_ngram_indices()
            if self.config.compile_hash else build_ngram_indices
        )
        return builder(
            ids,
            orders=self.orders,
            num_heads=self.config.num_heads,
            table_sizes=self.table_size,
            salts=self._salts,
            finals=self._finals,
            pad_id=self.config.pad_id,
            document_ids=document_ids,
            index_dtype=self.config.hash_index_dtype,
        )

    # -------------------------------------------------------------- gathering
    def _local_table_gather(self, ids: torch.Tensor) -> torch.Tensor:
        '''Gathers ``[N, local_num_tables]`` rows with device-resident tables.'''
        device = self.tables.device
        ids = ids.to(device=device, non_blocking=True) if ids.device != device else ids
        offsets = self._table_offsets.to(device=device)
        if offsets.dtype != ids.dtype:
            # Keep the row/offset arithmetic in the (possibly int32) index
            # dtype so the gather does not silently promote to int64.
            offsets = offsets.to(ids.dtype)
        rows = ids + offsets
        flat = rows.reshape(-1)
        sparse = (
            self.config.sparse_grad
            and self.tables.requires_grad
            and torch.is_grad_enabled()
        )
        if self.config.dedup_lookup:
            unique, inverse = torch.unique(flat, return_inverse=True)
        else:
            unique, inverse = flat, None
        if sparse:
            emb = _SparseTableGather.apply(self.tables, unique)
        else:
            emb = F.embedding(unique, self.tables.reshape(-1, self.head_dim))
        if inverse is not None:
            emb = emb.index_select(0, inverse)
        return emb.view(ids.shape[0], self._local_num_tables * self.head_dim)

    def _host_gather_cpu(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        '''Gathers rows into host memory (no H2D copy).

        Deduplicates requests when the configured heuristic expects reuse. On
        a random N-gram stream almost every row is unique, and the
        unique/inverse pair costs more than it saves; a cheap sample estimates
        the reuse rate first.
        '''
        ids = ids.detach().to('cpu').reshape(-1, self._local_num_tables)
        rows = (ids + self._host_offsets).reshape(-1)
        if rows.dtype != torch.long:
            rows = rows.long()  # index_select needs int64 on CPU
        dedup = self.config.offload_dedup
        if dedup and self.config.offload_dedup_min_reuse > 0 and rows.numel() > 16:
            sample = rows[: min(rows.numel(), 1024)]
            reuse = 1.0 - torch.unique(sample).numel() / sample.numel()
            dedup = bool(reuse >= self.config.offload_dedup_min_reuse)
        if dedup:
            unique, inverse = torch.unique(rows, return_inverse=True)
            host = self.tables.detach().reshape(-1, self.head_dim).index_select(0, unique)
            host = host.index_select(0, inverse)
        else:
            host = self.tables.detach().reshape(-1, self.head_dim).index_select(0, rows)
        return host.to(dtype)

    def _host_gather(self, ids: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        rows = self._host_gather_cpu(ids, dtype)
        if device.type == 'cuda':
            nbytes = rows.numel()
            if (
                self._pin_buffer is None
                or self._pin_buffer.numel() < nbytes
                or self._pin_buffer.dtype != rows.dtype
            ):
                # One reusable pinned staging buffer, grown on demand.
                self._pin_buffer = torch.empty(nbytes, dtype=rows.dtype, pin_memory=True)
            pinned = self._pin_buffer[:nbytes].view(rows.shape)
            pinned.copy_(rows)
            return pinned.to(device, non_blocking=True)
        return rows.to(device)

    def _local_lookup(self, ids: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._offload:
            return self._host_gather(ids, device, dtype)
        out = self._local_table_gather(ids)
        return out.to(dtype=dtype) if out.dtype != dtype else out

    def _sharded_lookup(self, indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        '''Sharded lookup with one index exchange and one embedding exchange.

        Rank ``r`` owns the contiguous table block
        ``[start_r, start_r + len_r)``. Every rank sends rank ``r`` its index
        columns for that block; rank ``r`` then gathers the block for *all*
        ranks' batches and sends each rank back its slice. Blocks may be
        uneven, so ``num_tables`` does not have to be divisible by the world
        size.

        The local table block sees gradients from every receiver; the reverse
        pass routes them back with the transposed splits. Callers therefore
        only need to scale the (already summed) table gradient by
        ``1 / world_size`` to match the dense-gradient averaging.
        '''
        batch, seq_len, num_tables = indices.shape
        device = indices.device
        world = self.world_size
        rank = self.rank
        head_dim = self.head_dim
        local_tables = self._local_num_tables
        rows = batch * seq_len
        idx_dtype = self.config.hash_index_dtype

        # 1) Send every rank its slice of the (local) indices. All ranks use
        #    the same batch shape, so each rank receives `rows * local_tables`
        #    columns from every source.
        slices = []
        in_splits = []
        for destination in range(world):
            start = self._block_starts[destination]
            length = self._block_lens[destination]
            slices.append(
                indices[:, :, start:start + length].to(idx_dtype).contiguous()
            )
            in_splits.append(rows * length)
        recv_idx = torch.empty(
            rows * local_tables * world, dtype=idx_dtype, device=device
        )
        dist.all_to_all_single(
            recv_idx, torch.cat([s.reshape(-1) for s in slices]),
            [rows * local_tables] * world, in_splits, group=self._shard_group,
        )

        # 2) Gather this rank's block for every rank's batch. Sources arrive in
        #    rank order, so rows [source * rows, (source + 1) * rows) belong to
        #    that source.
        local = self._local_lookup(
            recv_idx.view(rows * world, local_tables), device, dtype
        ).view(world, rows, local_tables * head_dim)

        # 3) Send each rank the embeddings for its own batch. Every rank's
        #    out_splits entry is the sender's block size; this is asymmetric
        #    when the blocks are uneven.
        out_splits = [rows * length * head_dim for length in self._block_lens]
        flat = local.reshape(-1)
        emb = _AllToAllSplit.apply(
            flat, [rows * local_tables * head_dim] * world, out_splits,
            self._shard_group,
        )

        out = local.new_empty(rows, num_tables * head_dim)
        offset = 0
        for source in range(world):
            start = self._block_starts[source]
            length = self._block_lens[source]
            size = rows * length * head_dim
            out[:, start * head_dim:(start + length) * head_dim] = emb[
                offset:offset + size
            ].view(rows, length * head_dim)
            offset += size
        return out.view(batch, seq_len, num_tables * head_dim)

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        '''Gathers the concatenated memory vector ``e_t`` for given indices.'''
        if indices.dim() != 3 or indices.shape[-1] != self.num_tables:
            raise ValueError(
                f'indices must be [B, L, {self.num_tables}], got {tuple(indices.shape)}'
            )
        dtype = self.w_v.weight.dtype
        if self.is_sharded:
            memory = self._sharded_lookup(indices, dtype)
        else:
            memory = self._local_lookup(
                indices.reshape(-1, self.num_tables), indices.device, dtype
            )
        return memory.view(indices.shape[0], indices.shape[1], self.d_mem)

    def prefetch_embeddings(self, indices: torch.Tensor) -> 'HostPrefetch':
        '''
        Host-offload prefetch: CPU gather + asynchronous H2D on a private
        CUDA stream. Call ``.wait()`` or pass the object to ``forward``.
        '''
        if not self._offload:
            return HostPrefetch(self.lookup(indices))
        if self.is_sharded:
            raise NotImplementedError(
                'prefetch_embeddings is only implemented for offload without '
                'table sharding; sharded lookups use all-to-all inside forward'
            )
        if indices.dim() != 3 or indices.shape[-1] != self.num_tables:
            raise ValueError(
                f'indices must be [B, L, {self.num_tables}], got {tuple(indices.shape)}'
            )
        device = self.w_v.weight.device
        dtype = self.w_v.weight.dtype
        rows_cpu = self._host_gather_cpu(indices.reshape(-1, self.num_tables), dtype)
        if device.type == 'cuda':
            if self._prefetch_stream is None:
                self._prefetch_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(self._prefetch_stream):
                rows = rows_cpu.to(device, non_blocking=True)
                event = torch.cuda.Event()
                event.record(self._prefetch_stream)
            return HostPrefetch(rows.view(indices.shape[0], indices.shape[1], -1), event)
        return HostPrefetch(
            rows_cpu.view(indices.shape[0], indices.shape[1], -1)
        )

    def gather_tables(self) -> torch.Tensor:
        '''All-gathers the full ``[num_tables, table_size, head_dim]`` table.'''
        if not self.is_sharded:
            return self.tables
        gathered = [torch.empty_like(self.tables) for _ in range(self.world_size)]
        dist.all_gather(gathered, self.tables.contiguous(), group=self._shard_group)
        return torch.cat(gathered, dim=0)

    def export_tables(self) -> torch.Tensor:
        '''Returns a detached CPU copy of the global table (every rank).'''
        return self.gather_tables().detach().to('cpu')

    def import_tables(self, full_tables: torch.Tensor) -> None:
        '''Loads a global ``[num_tables, table_size, head_dim]`` table shard-wise.

        The slice for this rank is copied in place, so this works for device,
        sharded and host-offloaded modules alike and supports loading a
        checkpoint saved with a different ``world_size`` (the shard is derived
        from the current rank/world, not stored in the tensor).
        '''
        expected = (self.num_tables, self.table_size, self.head_dim)
        if tuple(full_tables.shape) != expected:
            raise ValueError(
                f'full table must be {expected}, got {tuple(full_tables.shape)}'
            )
        start = self.rank * self._local_num_tables
        stop = start + self._local_num_tables
        shard = full_tables[start:stop].to(
            device=self.tables.device, dtype=self.tables.dtype
        )
        with torch.no_grad():
            self.tables.copy_(shard)

    def checkpoint_meta(self) -> dict:
        '''Serializable Engram payload for a training checkpoint.

        The full table is materialized on rank 0 only; other ranks return
        ``tables=None`` but still take part in the collective. ``token_map`` is
        a persistent buffer inside ``model.state_dict()`` and does not need to
        be duplicated here unless you want a rank-local copy.

        For sharded training prefer :meth:`checkpoint_shard`, which saves only
        this rank's table slice and avoids the rank-0 gather (a 5.7B fp32 table
        is ~22.8GB).
        '''
        tables = self.gather_tables().detach().to('cpu') if self.rank == 0 else None
        return {
            'tables': tables,
            'num_tables': self.num_tables,
            'table_size': self.table_size,
            'head_dim': self.head_dim,
            'world_size': self.world_size,
        }

    def checkpoint_shard(self) -> dict:
        '''Rank-local checkpoint piece: this rank's table slice, no collectives.

        Write one of these per rank (e.g. ``ckpt/step_1000.rank{rank}.pt``) and
        restore with :meth:`load_checkpoint_shard` (same world size) or with
        :meth:`load_checkpoint_shards` on all rank files (any world size).
        '''
        return {
            'format': 'engram-shard-v1',
            'rank': self.rank,
            'world_size': self.world_size,
            'num_tables': self.num_tables,
            'table_size': self.table_size,
            'head_dim': self.head_dim,
            'tables': self.tables.detach().to('cpu'),
        }

    def load_checkpoint_shard(self, shard: dict) -> None:
        '''Restores this rank's slice from :meth:`checkpoint_shard`.

        The checkpoint must have been written by the same world size; for a
        different world size collect every rank's shard and pass them to
        :meth:`load_checkpoint_shards` (or use the full
        :meth:`checkpoint_meta` format).
        '''
        saved_rank = int(shard['rank'])
        saved_world = int(shard['world_size'])
        if saved_world != self.world_size:
            raise ValueError(
                f'checkpoint shard has world_size={saved_world}, current '
                f'world_size={self.world_size}; use load_checkpoint_shards '
                'with all rank files to reshard'
            )
        if saved_rank != self.rank:
            raise ValueError(
                f'checkpoint shard was saved by rank {saved_rank}, current rank '
                f'is {self.rank}'
            )
        expected = (self.num_tables, self.table_size, self.head_dim)
        if (int(shard['num_tables']), int(shard['table_size']),
                int(shard['head_dim'])) != expected:
            raise ValueError(
                f'checkpoint shard geometry does not match module: {expected}'
            )
        shard_tables = shard['tables']
        if tuple(shard_tables.shape) != (
            self._local_num_tables, self.table_size, self.head_dim
        ):
            raise ValueError(
                f'shard tables must be [{self._local_num_tables}, '
                f'{self.table_size}, {self.head_dim}], got '
                f'{tuple(shard_tables.shape)}'
            )
        with torch.no_grad():
            self.tables.copy_(
                shard_tables.to(device=self.tables.device, dtype=self.tables.dtype)
            )

    def load_checkpoint_shards(self, shards) -> None:
        '''Loads one saved shard per rank (any world size) and reshard.

        ``shards`` must contain one ``checkpoint_shard()`` dict per original
        rank; they are concatenated in rank order into the global table and
        then sliced for the current world size.
        '''
        shards = list(shards)
        world = len(shards)
        geometry = {
            (int(s['num_tables']), int(s['table_size']), int(s['head_dim']))
            for s in shards
        }
        if len(geometry) != 1:
            raise ValueError(f'inconsistent checkpoint shard geometry: {geometry}')
        if world != int(shards[0]['world_size']):
            raise ValueError(
                f'expected {shards[0]["world_size"]} shards, got {world}'
            )
        shards = sorted(shards, key=lambda s: int(s['rank']))
        if [int(s['rank']) for s in shards] != list(range(world)):
            raise ValueError('checkpoint shards must have ranks 0..world_size-1')
        full = torch.cat(
            [s['tables'].to('cpu') for s in shards], dim=0
        )
        self.import_tables(full)

    def load_checkpoint_meta(self, meta: dict) -> None:
        '''Restores from :meth:`checkpoint_meta` (world-size agnostic).'''
        tables = meta.get('tables')
        if tables is None:
            return
        self.import_tables(tables)

    def scale_table_grads(self, factor: float) -> None:
        '''Scales the table gradient in place (sparse or dense).'''
        grad = self.tables.grad
        if grad is None:
            return
        if grad.is_sparse:
            grad = grad.coalesce()
            grad._values().mul_(factor)
        else:
            grad.mul_(factor)

    def prepare_sharded_grads_for_ddp(self) -> None:
        '''Makes sharded Engram grads match a mean-reduced DDP dense gradient.

        With the index/embedding exchange, each rank's local table block has
        already accumulated the gradient contributions of *all* ranks' batches
        (the reverse all-to-all sums them). DDP averages dense gradients over
        ranks, so the already-summed table gradient only needs the ``1 /
        world_size`` scaling; another all-reduce would double count. Call this
        after ``backward()`` and before the optimizer step.
        '''
        if not self.is_sharded:
            return
        grad = self.tables.grad
        if grad is None:
            return
        if grad.is_sparse:
            grad._values().mul_(1.0 / self.world_size)
        else:
            grad.mul_(1.0 / self.world_size)

    def embedding_parameters(self) -> list:
        '''Parameters that should use Adam with the sparse-friendly settings.'''
        return [self.tables]

    def engram_parameter_groups(
        self, lr_multiplier: float = 5.0, weight_decay: float = 0.0
    ) -> list:
        '''
        Parameter groups for optimizers that understand ``lr_multiplier``.

        The paper trains the Engram embedding with Adam at 5x the backbone LR
        and weight decay 0. The caller is responsible for applying the
        multiplier (torch.optim does not read ``lr_multiplier`` by itself).
        '''
        return [{
            'params': [self.tables],
            'lr_multiplier': float(lr_multiplier),
            'weight_decay': float(weight_decay),
        }]

    @property
    def sparse_parameter_count(self) -> int:
        '''Parameters in this rank's table shard (host or device).'''
        return self.tables.numel()

    @property
    def global_sparse_parameter_count(self) -> int:
        return self.num_tables * self.table_size * self.head_dim

    @property
    def dense_parameter_count(self) -> int:
        return sum(
            p.numel() for p in self.parameters() if p is not self.tables
        )

    @property
    def active_parameter_count(self) -> int:
        '''Dense parameters plus the rows touched by one token (one per table).'''
        return self.dense_parameter_count + self.num_tables * self.head_dim

    @property
    def host_parameter_bytes(self) -> int:
        '''Bytes of the offloaded table shard in host memory (0 otherwise).'''
        if not self._offload:
            return 0
        return self.tables.numel() * self.tables.element_size()

    def extra_repr(self) -> str:
        extras = ''
        if self.is_sharded:
            extras += f', shard={self.rank}/{self.world_size}, local_tables={self.local_num_tables}'
        if self._offload:
            extras += f', host_offload={self.host_parameter_bytes / 2**20:.1f}MiB'
        if self.config.activation_offload:
            extras += ', activation_offload=True'
        return (
            f'orders={self.orders}, heads={self.config.num_heads}, '
            f'head_dim={self.head_dim}, d_mem={self.d_mem}, '
            f'tables={self.num_tables}, table_size={self.table_size}, '
            f'branches={self.num_branches}, '
            f'sparse_params={self.sparse_parameter_count:,}, '
            f'dense_params={self.dense_parameter_count:,}'
            f'{extras}'
        )

    # ---------------------------------------------------------------- forward
    def _causal_conv(self, v_tilde: torch.Tensor) -> torch.Tensor:
        branches, batch, seq_len, hidden = v_tilde.shape
        flat = v_tilde.reshape(branches * batch, seq_len, hidden)
        conv_in = self.conv_norm(flat).transpose(1, 2)
        conv_in = F.pad(conv_in, (self._conv_pad, 0))
        conv_out = F.conv1d(
            conv_in,
            self.conv.weight,
            dilation=self.conv.dilation,
            groups=hidden,
        )
        return F.silu(conv_out).transpose(1, 2).view(branches, batch, seq_len, hidden)

    def _activation_offload_context(self):
        '''Creates the saved-tensors hooks used by ``activation_offload``.

        Returns a no-op context unless offload is enabled, grad mode is
        active, CUDA is available and the dense parameters live on CUDA.
        Saved tensors are copied asynchronously to pinned host memory on a
        private stream; backward unpacks them back onto their original device.
        Parameters (including views into their storage) stay on the device.
        '''
        if (
            not self.config.activation_offload
            or not torch.is_grad_enabled()
            or not torch.cuda.is_available()
        ):
            return nullcontext()
        device = self.w_v.weight.device
        if device.type != 'cuda':
            return nullcontext()
        streams = self._activation_offload_streams
        min_bytes = self.config.activation_offload_min_bytes
        param_storages = {
            p.untyped_storage().data_ptr() for p in self.parameters()
        }

        def get_stream(dev):
            index = dev.index if dev.index is not None else torch.cuda.current_device()
            stream = streams.get(index)
            if stream is None:
                stream = torch.cuda.Stream(device=dev)
                streams[index] = stream
            return stream

        def pack(tensor):
            if not isinstance(tensor, torch.Tensor):
                return tensor
            if tensor.device.type != 'cuda' or tensor.is_sparse:
                return tensor
            if tensor.untyped_storage().data_ptr() in param_storages:
                return tensor
            if tensor.numel() * tensor.element_size() < min_bytes:
                return tensor
            try:
                host = torch.empty(
                    tensor.shape, dtype=tensor.dtype, device='cpu',
                    pin_memory=True,
                )
            except RuntimeError:
                host = torch.empty(tensor.shape, dtype=tensor.dtype, device='cpu')
            stream = get_stream(tensor.device)
            current = torch.cuda.current_stream(tensor.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                host.copy_(tensor.detach(), non_blocking=True)
                event = torch.cuda.Event()
                event.record(stream)
            # The copy reads this storage on a non-default stream; keep the
            # caching allocator from reusing it until that copy is queued.
            tensor.record_stream(stream)
            self._activation_offload_count += 1
            return _OffloadedActivation(
                host=host, device=tensor.device, event=event
            )

        def unpack(saved):
            if isinstance(saved, _OffloadedActivation):
                saved.event.synchronize()
                return saved.host.to(saved.device)
            return saved

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        indices: Optional[torch.Tensor] = None,
        memory: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
    ) -> EngramOutput:
        '''
        Args:
            hidden_states: ``[B, L, D]`` or ``[M, B, L, D]`` where ``M`` must
                equal ``config.num_branches``.
            input_ids: int64 ``[B, L]`` raw token ids. Required when
                ``indices`` is not provided.
            indices: Optional precomputed ``[B, L, num_tables]`` hash indices,
                e.g. from ``prefetch_indices``.
            memory: Optional precomputed ``[B, L, d_mem]`` memory (or a
                :class:`HostPrefetch`), e.g. from ``prefetch_embeddings``.
            document_ids: Optional ``[B, L]`` packed-document segment ids. The
                N-gram window is reset at segment boundaries (ignored when
                ``indices`` is supplied).

        Returns:
            EngramOutput with the residual-updated hidden states.
        '''
        if hidden_states.dim() not in (3, 4):
            raise ValueError(
                f'hidden_states must be [B,L,D] or [M,B,L,D], got {tuple(hidden_states.shape)}'
            )
        multi_branch = hidden_states.dim() == 4
        if multi_branch:
            num_branches, batch, seq_len, hidden_size = hidden_states.shape
            if num_branches != self.num_branches:
                raise ValueError(
                    f'expected {self.num_branches} branches, got {num_branches}'
                )
        else:
            batch, seq_len, hidden_size = hidden_states.shape
            num_branches = 1
            if self.num_branches != 1:
                raise ValueError(
                    'multi-branch Engram expects hidden_states shaped '
                    f'[{self.num_branches}, B, L, D], got {tuple(hidden_states.shape)}'
                )
        if hidden_size != self.hidden_size:
            raise ValueError(
                f'hidden size mismatch: module={self.hidden_size}, input={hidden_size}'
            )

        if indices is None:
            if input_ids is None:
                raise ValueError('either input_ids or indices must be provided')
            if input_ids.dim() != 2 or input_ids.shape != (batch, seq_len):
                raise ValueError(
                    f'input_ids must be [{batch}, {seq_len}], got {tuple(input_ids.shape)}'
                )
            indices = self.prefetch_indices(input_ids, document_ids=document_ids)
        if indices.dim() != 3 or indices.shape[:2] != (batch, seq_len):
            raise ValueError(
                f'indices must be [{batch}, {seq_len}, num_tables], got {tuple(indices.shape)}'
            )

        if isinstance(memory, HostPrefetch):
            memory = memory.wait()
        if memory is not None and (memory.dim() != 3 or memory.shape[:2] != (batch, seq_len)):
            raise ValueError(
                f'memory must be [{batch}, {seq_len}, d_mem], got {tuple(memory.shape)}'
            )

        h = hidden_states.unsqueeze(0) if not multi_branch else hidden_states

        with self._activation_offload_context():
            # Chunked gate/value path: bounds the peak lookup buffer to
            # [B, chunk, d_mem]. The causal conv runs on the full sequence.
            chunk = self.config.memory_chunk_size
            if chunk is not None and seq_len > chunk:
                v_tilde_parts, gate_parts = [], []
                for start in range(0, seq_len, chunk):
                    stop = min(start + chunk, seq_len)
                    idx_chunk = indices[:, start:stop]
                    mem_chunk = (
                        self.lookup(idx_chunk) if memory is None
                        else memory[:, start:stop]
                    )
                    v_part, g_part = self._memory_path(h[:, :, start:stop], mem_chunk)
                    v_tilde_parts.append(v_part)
                    gate_parts.append(g_part)
                v_tilde = torch.cat(v_tilde_parts, dim=2)
                gate = torch.cat(gate_parts, dim=2)
            else:
                if memory is None:
                    memory = self.lookup(indices)
                v_tilde, gate = self._memory_path(h, memory)

            y = self._causal_conv(v_tilde) + v_tilde
            out = h + y
        if multi_branch:
            return EngramOutput(hidden_states=out, gate=gate, indices=indices)
        return EngramOutput(hidden_states=out[0], gate=gate[0], indices=indices)

    def _memory_path(self, h: torch.Tensor, memory: torch.Tensor) -> tuple:
        '''Gate and value path for ``h [M,B,L,D]`` and ``memory [B,L,d_mem]``.'''
        gates, values = [], []
        for branch in range(self.num_branches):
            q = self.q_norm(h[branch]).float()
            k = self.w_k[branch](memory)
            k_normed = self.k_norm(k).float()
            logits = (q * k_normed).sum(dim=-1, keepdim=True) * self.scale
            alpha = torch.sigmoid(logits + self.gate_bias[branch].float())
            alpha = alpha.to(h.dtype)
            values.append(alpha * self.w_v(memory))
            gates.append(alpha.squeeze(-1))
        return torch.stack(values, dim=0), torch.stack(gates, dim=0)

    # -------------------------------------------------------------- streaming
    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> EngramState:
        '''Initializes the streaming-decode cache for a batch.'''
        if device is None:
            device = self.w_v.weight.device
        if dtype is None:
            dtype = self.w_v.weight.dtype
        conv_v = torch.zeros(
            self.num_branches, batch_size, self._conv_pad, self.hidden_size,
            device=device, dtype=dtype,
        )
        past_ids = torch.full(
            (batch_size, self.config.max_order - 1),
            self.config.pad_id,
            device=device, dtype=torch.long,
        )
        doc_id = torch.full((batch_size,), -1, device=device, dtype=torch.long)
        return EngramState(conv_v=conv_v, past_ids=past_ids, doc_id=doc_id)

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        state: EngramState,
        document_ids: Optional[torch.Tensor] = None,
    ) -> EngramStepOutput:
        '''
        One streaming step (decode one token per batch element).

        Args:
            hidden_states: ``[B, D]`` or ``[M, B, D]`` hidden for the new token.
            input_ids: ``[B]`` or ``[B, 1]`` new token ids.
            state: Cache from the previous step (``init_state`` for the first).
            document_ids: Optional ``[B]`` or ``[B, 1]`` document ids. A change
                resets the N-gram window and conv cache for that element.
        '''
        if hidden_states.dim() not in (2, 3):
            raise ValueError(
                f'hidden_states must be [B,D] or [M,B,D], got {tuple(hidden_states.shape)}'
            )
        multi_branch = hidden_states.dim() == 3
        if multi_branch:
            branches, batch, hidden = hidden_states.shape
            if branches != self.num_branches:
                raise ValueError(f'expected {self.num_branches} branches, got {branches}')
            h = hidden_states
        else:
            batch, hidden = hidden_states.shape
            if self.num_branches != 1:
                raise ValueError('multi-branch Engram needs [M, B, D] hidden states')
            h = hidden_states.unsqueeze(0)
        if hidden != self.hidden_size:
            raise ValueError(
                f'hidden size mismatch: module={self.hidden_size}, input={hidden}'
            )

        ids = input_ids.reshape(batch) if input_ids.dim() == 2 else input_ids
        if ids.dim() != 1 or ids.shape[0] != batch:
            raise ValueError(f'input_ids must be [B] or [B,1], got {tuple(input_ids.shape)}')
        if state.past_ids.shape != (batch, self.config.max_order - 1):
            raise ValueError(
                f'state batch mismatch: past_ids {tuple(state.past_ids.shape)}'
            )
        if state.conv_v.shape != (
            self.num_branches, batch, self._conv_pad, self.hidden_size
        ):
            raise ValueError(f'state conv_v mismatch: {tuple(state.conv_v.shape)}')

        past_ids = state.past_ids
        conv_v = state.conv_v
        doc_ids = None
        if document_ids is not None:
            doc_ids = document_ids.reshape(batch) if document_ids.dim() == 2 else document_ids
            if doc_ids.dim() != 1 or doc_ids.shape[0] != batch:
                raise ValueError(
                    f'document_ids must be [B] or [B,1], got {tuple(document_ids.shape)}'
                )
            doc_ids = doc_ids.to(device=past_ids.device, dtype=torch.long)
            if state.doc_id is not None:
                reset = state.doc_id != doc_ids
                if bool(reset.any()):
                    # New document: no N-gram or conv context may leak across.
                    pad = torch.full_like(past_ids, self.config.pad_id)
                    past_ids = torch.where(reset.unsqueeze(1), pad, past_ids)
                    conv_v = conv_v.masked_fill(
                        reset.view(1, batch, 1, 1), 0
                    )

        window = torch.cat([past_ids, ids.unsqueeze(1)], dim=1)
        indices = self.prefetch_indices(window)[:, -1:, :]
        memory = self.lookup(indices)  # [B, 1, d_mem]

        gates = []
        v_tilde = []
        for branch in range(self.num_branches):
            q = self.q_norm(h[branch]).float()
            k = self.w_k[branch](memory.squeeze(1))
            k_normed = self.k_norm(k).float()
            logits = (q * k_normed).sum(dim=-1, keepdim=True) * self.scale
            alpha = torch.sigmoid(logits + self.gate_bias[branch].float()).to(h.dtype)
            v_tilde.append(alpha * self.w_v(memory.squeeze(1)))
            gates.append(alpha.squeeze(-1))

        v_tilde = torch.stack(v_tilde, dim=0)  # [M, B, D]
        window_v = torch.cat([conv_v, v_tilde.unsqueeze(2)], dim=2)  # [M,B,C+1,D]
        flat = window_v.reshape(self.num_branches * batch, self._conv_pad + 1, self.hidden_size)
        conv_in = self.conv_norm(flat).transpose(1, 2)
        conv_out = F.conv1d(
            conv_in,
            self.conv.weight,
            dilation=self.conv.dilation,
            groups=self.hidden_size,
        )  # [M*B, D, 1]
        conv_y = F.silu(conv_out).squeeze(2).view(self.num_branches, batch, hidden)
        y = conv_y + v_tilde  # [M, B, D]
        out = h + y

        new_state = EngramState(
            conv_v=window_v[:, :, 1:, :].detach(),
            past_ids=torch.cat([past_ids[:, 1:], ids.unsqueeze(1)], dim=1),
            doc_id=(doc_ids if doc_ids is not None else state.doc_id),
        )
        gate = torch.stack(gates, dim=0)
        if multi_branch:
            return EngramStepOutput(out, new_state, gate)
        return EngramStepOutput(out[0], new_state, gate[0])


def _hashing_signature(engram: Engram) -> tuple:
    config = engram.config
    token_map = engram.token_map.detach().to('cpu')
    mapping_digest = None
    if token_map.numel():
        import hashlib
        mapping_digest = hashlib.sha1(
            token_map.contiguous().numpy().tobytes()
        ).hexdigest()
    return (
        config.ngram_orders,
        config.num_heads,
        config.table_size,
        config.hash_seed,
        config.pad_id,
        config.max_order,
        mapping_digest,
    )


def share_engram_indices(
    engrams,
    input_ids: torch.Tensor,
    document_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    '''Computes N-gram indices once for a set of identically-hashed Engrams.

    Layers that share ``(orders, num_heads, table_size, hash_seed, pad_id,
    token_map)`` hash the same tokens to the same indices, so a model can run
    the hash kernel once and pass the result to every Engram layer. This saves
    one hash pass per layer (e.g. layers 2 and 15 in the paper).

    Raises ``ValueError`` if the modules do not share the hashing setup (they
    may still have different ``hidden_size``, branches or conv settings).
    '''
    engrams = list(engrams)
    if not engrams:
        raise ValueError('share_engram_indices needs at least one Engram')
    first = engrams[0]
    if not isinstance(first, Engram):
        raise TypeError(f'expected Engram, got {type(first).__name__}')
    signature = _hashing_signature(first)
    for other in engrams[1:]:
        if not isinstance(other, Engram):
            raise TypeError(f'expected Engram, got {type(other).__name__}')
        if _hashing_signature(other) != signature:
            raise ValueError(
                'Engram modules do not share the same hashing configuration; '
                'compute indices per group instead'
            )
    return first.prefetch_indices(input_ids, document_ids=document_ids)
