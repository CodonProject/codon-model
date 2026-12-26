'''
Functional building blocks for Engram conditional memory.

This module implements the lookup side of the Engram paper
(arXiv:2601.07372) in a device-agnostic, inference-friendly way:

1. Tokenizer compression: a many-to-one map ``P: V -> V'`` derived from the
   normalized text of each token (see ``PackedTokenizer.build_token_compression``).
2. Suffix N-gram hashing: for each position ``t`` and each N-gram order ``n``
   in ``orders``, ``K`` independent multiplicative-XOR hashes address ``K``
   disjoint embedding tables.
3. Table lookup: gather the per-head rows and concatenate them into one
   memory vector ``e_t`` of dimension ``len(orders) * K * head_dim``.

All hashing is deterministic, integer-only and depends exclusively on the
current and previous tokens, so the resulting indices are causal and can be
prefetched asynchronously (e.g. from host DRAM) before the forward pass.

The hashing is vectorized: the old scalar implementation launched one kernel
per (order, head, position); this version builds the shifted windows once and
mixes all heads of an order with a single broadcast, which is the hot path when
``orders=(2, 3)`` and ``num_heads=8``.
'''

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    'make_ngram_salts',
    'build_ngram_indices',
    'lookup_ngram_embeddings',
    'apply_token_compression',
    'MASK31',
]

MASK31 = 0x7FFFFFFF


def _splitmix64(x: int) -> int:
    '''One SplitMix64 step, used only on the host to generate salts.'''
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def make_ngram_salts(
    num_orders: int,
    num_heads: int,
    max_order: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    '''
    Precomputes per-(order, head, position) hash salts.

    Args:
        num_orders: Number of N-gram orders (``len(orders)``).
        num_heads: Number of hash heads per order (paper: K=8).
        max_order: Maximum N-gram order (paper: N=3).
        seed: Base seed. Different seeds produce independent tables.

    Returns:
        A tuple ``(salts, finals)``:
        - ``salts``: int64 ``[num_orders, num_heads, max_order]``.
        - ``finals``: int64 ``[num_orders, num_heads]`` used for the final
          avalanche step after XOR-combining the per-position hashes.
        All values are in ``[0, 2**31)`` so tensor arithmetic cannot overflow.
    '''
    if num_orders <= 0 or num_heads <= 0 or max_order <= 0:
        raise ValueError('num_orders, num_heads and max_order must be positive')

    salts = torch.empty(num_orders, num_heads, max_order, dtype=torch.long)
    finals = torch.empty(num_orders, num_heads, dtype=torch.long)
    state = int(seed) & 0xFFFFFFFFFFFFFFFF
    for n in range(num_orders):
        for k in range(num_heads):
            for p in range(max_order):
                state = _splitmix64(state)
                salts[n, k, p] = (state >> 1) & MASK31
            state = _splitmix64(state)
            finals[n, k] = (state >> 1) & MASK31
    return salts, finals


_TABLE_SIZE_CACHE: Dict[Tuple[Tuple[int, ...], str], torch.Tensor] = {}


def _size_tensor(table_sizes: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    '''
    Cached ``[1, 1, num_tables]`` modulus tensor.

    ``torch.as_tensor(python_tuple, device='cuda')`` is a blocking H2D copy: it
    drains the device stream on every call, so rebuilding it per Engram layer
    per forward serializes CPU with the GPU queue. The sizes are static (they
    come from the config), so cache one copy per (sizes, device).
    '''
    key = (tuple(table_sizes), str(device))
    # Do not cache under torch.compile: with CUDA-graph capture the cached tensor
    # becomes a graph output that is overwritten at the next replay.
    compiling = torch.compiler.is_compiling()
    tensor = None if compiling else _TABLE_SIZE_CACHE.get(key)
    if tensor is None:
        tensor = torch.as_tensor(table_sizes, dtype=torch.long, device=device).view(1, 1, -1)
        if not compiling:
            if len(_TABLE_SIZE_CACHE) >= 8:
                _TABLE_SIZE_CACHE.pop(next(iter(_TABLE_SIZE_CACHE)))
            _TABLE_SIZE_CACHE[key] = tensor
    return tensor


def _mix(x: torch.Tensor, salt: Union[int, torch.Tensor]) -> torch.Tensor:
    '''
    31-bit multiplicative-XOR mix for non-negative int64 tensors.

    Keeping every intermediate below ``2**31`` guarantees that int64 tensor
    arithmetic cannot overflow and that signed right shifts are unnecessary.

    ``salt`` may be a Python int (scalar path, used by reference tests) or a
    tensor broadcastable against ``x`` (vectorized path).
    '''
    if isinstance(salt, torch.Tensor):
        salt = salt.to(device=x.device, dtype=torch.long)
        x = (x + salt) & MASK31
    else:
        x = (x + int(salt)) & MASK31
    x = (x * 0x9E3779B1) & MASK31
    x = x ^ (x >> 13)
    x = (x * 0x85EBCA6B) & MASK31
    x = x ^ (x >> 16)
    return x


def apply_token_compression(input_ids: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    '''Maps raw token ids through a ``[raw_vocab] -> compressed`` long tensor.'''
    if mapping.dim() != 1:
        raise ValueError(f'mapping must be 1-D, got shape {tuple(mapping.shape)}')
    return mapping[input_ids.to(mapping.device)]


def _segment_starts(document_ids: torch.Tensor) -> torch.Tensor:
    '''``[B, L]`` index of the first token of the document containing each position.'''
    if document_ids.dim() != 2:
        raise ValueError(
            f'document_ids must be [batch, seq_len], got {tuple(document_ids.shape)}'
        )
    batch, seq_len = document_ids.shape
    starts = torch.zeros_like(document_ids, dtype=torch.bool)
    starts[:, 0] = True
    if seq_len > 1:
        starts[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
    positions = torch.arange(seq_len, device=document_ids.device)
    positions = positions.view(1, seq_len).expand(batch, seq_len)
    return torch.cummax(torch.where(starts, positions, torch.zeros_like(positions)), dim=1).values


def build_ngram_indices(
    input_ids: torch.Tensor,
    orders: Sequence[int] = (2, 3),
    num_heads: int = 8,
    table_sizes: Union[int, Sequence[int]] = 262_144,
    salts: torch.Tensor = None,
    finals: torch.Tensor = None,
    pad_id: int = 0,
    seed: int = 0,
    document_ids: Optional[torch.Tensor] = None,
    index_dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    '''
    Computes causal suffix N-gram hash indices (vectorized).

    For every position ``t`` and order ``n`` the suffix
    ``(x[t-n+1], ..., x[t])`` is formed; sequences shorter than ``n`` are
    left-padded with ``pad_id``. Each of the ``num_heads`` heads computes
    ``hash = XOR_p mix(x[t-n+1+p], salt[n, head, p])``, applies a final mix
    and reduces modulo the prime table size.

    Args:
        input_ids: int64 ``[batch, seq_len]`` (already token-compressed).
        orders: N-gram orders, e.g. ``(2, 3)``. Order 1 is allowed.
        num_heads: Hash heads per order (paper: K=8).
        table_sizes: Either one shared size or one size per table. The total
            number of tables is ``len(orders) * num_heads``.
        salts / finals: Optional precomputed salts from ``make_ngram_salts``.
            When omitted they are generated on the host from ``seed``.
        pad_id: Id used for left padding; should not be a real content token.
        seed: Host seed used when ``salts`` / ``finals`` are not provided.
        document_ids: Optional int64 ``[batch, seq_len]`` segment ids for packed
            sequences (e.g. multiple documents concatenated into one row). The
            N-gram window is reset at every segment boundary, so tokens from a
            previous document can never leak into the next one. This is the
            functional equivalent of encoding each document separately and
            concatenating the resulting indices.
        index_dtype: Output dtype for the indices, ``torch.int64`` (default) or
            ``torch.int32``.  ``int32`` halves the bandwidth of the index tensor
            (hash output, sharded all-to-all messages, embedding offsets); the
            hash itself is computed in int64 and casts once at the end. Safe
            whenever the largest table row id fits in int32.

    Returns:
        Index tensor ``[batch, seq_len, len(orders) * num_heads]`` with dtype
        ``index_dtype``.
    '''
    if input_ids.dim() != 2:
        raise ValueError(f'input_ids must be [batch, seq_len], got {tuple(input_ids.shape)}')
    if not input_ids.dtype in (torch.long, torch.int64):
        raise TypeError(f'input_ids must be int64, got {input_ids.dtype}')
    if index_dtype not in (torch.int64, torch.int32):
        raise TypeError(f'index_dtype must be torch.int64 or torch.int32, got {index_dtype}')

    orders = tuple(int(n) for n in orders)
    if not orders or any(n <= 0 for n in orders):
        raise ValueError(f'orders must be a non-empty sequence of positive ints, got {orders}')

    num_tables = len(orders) * num_heads
    if isinstance(table_sizes, int):
        table_sizes = (int(table_sizes),) * num_tables
    table_sizes = tuple(int(m) for m in table_sizes)
    if len(table_sizes) != num_tables:
        raise ValueError(
            f'expected {num_tables} table sizes, got {len(table_sizes)}'
        )
    if any(m <= 0 for m in table_sizes):
        raise ValueError(f'table sizes must be positive, got {table_sizes}')

    max_order = max(orders)
    if salts is None or finals is None:
        salts, finals = make_ngram_salts(len(orders), num_heads, max_order, seed=seed)
    if not isinstance(salts, torch.Tensor):
        salts = torch.as_tensor(salts, dtype=torch.long)
    if not isinstance(finals, torch.Tensor):
        finals = torch.as_tensor(finals, dtype=torch.long)
    if tuple(salts.shape) != (len(orders), num_heads, max_order):
        raise ValueError(
            f'salts must be [{len(orders)}, {num_heads}, {max_order}], '
            f'got {tuple(salts.shape)}'
        )
    if tuple(finals.shape) != (len(orders), num_heads):
        raise ValueError(
            f'finals must be [{len(orders)}, {num_heads}], got {tuple(finals.shape)}'
        )
    device = input_ids.device
    salts = salts.to(device=device, dtype=torch.long)
    finals = finals.to(device=device, dtype=torch.long)

    batch, seq_len = input_ids.shape
    if document_ids is not None:
        if document_ids.shape != input_ids.shape:
            raise ValueError(
                f'document_ids must match input_ids shape {tuple(input_ids.shape)}, '
                f'got {tuple(document_ids.shape)}'
            )
        seg_start = _segment_starts(document_ids.to(device))
    else:
        seg_start = None

    # padded[:, t + max_order - 1] == input_ids[:, t]; padding is causal.
    padded = F.pad(input_ids, (max_order - 1, 0), value=int(pad_id))
    windows = torch.stack(
        [padded[:, p:p + seq_len] for p in range(max_order)], dim=-1
    )  # [B, L, max_order]
    if seg_start is not None:
        positions = torch.arange(seq_len, device=device).view(1, seq_len)
        for p in range(max_order):
            offset = max_order - 1 - p
            source = positions - offset
            valid = (source >= 0) & (source >= seg_start)
            windows[..., p] = torch.where(
                valid,
                windows[..., p],
                torch.full_like(windows[..., p], int(pad_id)),
            )

    tables_out = []
    for order_index, order in enumerate(orders):
        # One broadcast per position; all heads are mixed together.
        h = torch.zeros(
            (batch, seq_len, num_heads), dtype=torch.long, device=device
        )
        for p in range(max_order - order, max_order):
            column = windows[..., p].unsqueeze(-1)  # [B, L, 1]
            h = h ^ _mix(column, salts[order_index, :, p].view(1, 1, -1))
        h = _mix(h, finals[order_index].view(1, 1, -1))
        tables_out.append(h)

    indices = torch.cat(tables_out, dim=-1)  # [B, L, N*K]
    sizes = _size_tensor(table_sizes, device)
    indices = indices % sizes
    return indices if index_dtype == torch.int64 else indices.to(index_dtype)


def lookup_ngram_embeddings(
    indices: torch.Tensor,
    table: torch.Tensor,
    table_size: int = None,
) -> torch.Tensor:
    '''
    Gathers N-gram embeddings.

    Args:
        indices: int64 ``[batch, seq_len, num_tables]`` from
            ``build_ngram_indices``.
        table: ``[num_tables, table_size, head_dim]`` embedding parameter. All
            tables must share the same size (the block module enforces this so
            that a single ``F.embedding`` call can address them all).
        table_size: Optional override; defaults to ``table.shape[1]``.

    Returns:
        ``[batch, seq_len, num_tables * head_dim]`` memory vectors ``e_t``.
    '''
    if indices.dim() != 3:
        raise ValueError(f'indices must be [batch, seq_len, num_tables], got {tuple(indices.shape)}')
    if table.dim() != 3:
        raise ValueError(f'table must be [num_tables, table_size, head_dim], got {tuple(table.shape)}')

    num_tables, size, head_dim = table.shape
    if table_size is not None and int(table_size) != size:
        raise ValueError(f'table_size mismatch: got {table_size}, table has {size}')
    if indices.shape[-1] != num_tables:
        raise ValueError(
            f'indices has {indices.shape[-1]} tables but table parameter has {num_tables}'
        )

    batch, seq_len, _ = indices.shape
    offsets = (torch.arange(num_tables, device=indices.device, dtype=torch.long) * size)
    flat = (indices + offsets.view(1, 1, num_tables)).reshape(-1)
    # F.embedding requires a 2-D weight; flatten [num_tables, size] rows.
    embeddings = F.embedding(flat, table.reshape(num_tables * size, head_dim))
    return embeddings.view(batch, seq_len, num_tables, head_dim).reshape(
        batch, seq_len, num_tables * head_dim
    )
