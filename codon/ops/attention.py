from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F
import math
from functools import lru_cache
import os
import weakref
import torch.utils._pytree as _pytree

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:  # pragma: no cover - older torch without the SDPA context manager
    SDPBackend = None
    sdpa_kernel = None


@dataclass
class AttentionOutput:
    '''
    Output of the attention mechanism.

    Args:
        output (torch.Tensor): The output tensor from the attention mechanism.
        attention_weights (Optional[torch.Tensor], optional): Attention weights. Defaults to None.
        past_key_value (Optional[Tuple[torch.Tensor, torch.Tensor]], optional): 
            Cached key and value tensors for autoregressive generation. Defaults to None.
    '''
    output: torch.Tensor
    attention_weights: Optional[torch.Tensor] = None
    past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    payload: Optional[dict] = None


# Register as a pytree node so torch.export can handle blocks that return the
# dataclass directly (e.g. `torch.export.export(block, (x,))`), not only wrappers
# that unwrap `.output`. Non-tensor fields (None / cache objects / payload dicts)
# are handled by the dataclass flatten/unflatten functions.
if hasattr(_pytree, 'register_dataclass') and AttentionOutput not in _pytree.SUPPORTED_NODES:
    _pytree.register_dataclass(AttentionOutput)


# torch >= 2.5 SDPA natively supports GQA (`enable_gqa`), avoiding the copy of K/V to the query head count.
# Probe it with one tiny-tensor call instead of inspect.signature (that builtin has no signature on some platforms).
def _probe_gqa_sdpa() -> bool:
    try:
        q = torch.zeros(1, 2, 1, 4)
        k = torch.zeros(1, 1, 1, 4)
        v = torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return True
    except (TypeError, RuntimeError):
        return False


_SUPPORTS_GQA_SDPA = _probe_gqa_sdpa()

# cuDNN's fused attention is the fastest SDPA backend for prefill on recent
# GPUs (2-2.4x faster than the mem-efficient fallback on sm120, bf16,
# seq >= 1024), but PyTorch's default priority tries mem-efficient first.
# Opt in explicitly for shapes the cuDNN kernel supports; unsupported shapes
# (head_dim > 128, fp32, older GPUs) keep the default backend order.
_CUDNN_ATTENTION_OK = os.environ.get('CODON_DISABLE_CUDNN_ATTENTION', '') not in ('1', 'true', 'yes')


def _cudnn_sdpa_eligible(query_states: torch.Tensor, dropout: float) -> bool:
    '''Whether to try cuDNN fused attention for this SDPA call.'''
    if not _CUDNN_ATTENTION_OK or sdpa_kernel is None or not query_states.is_cuda:
        return False
    if query_states.dtype not in (torch.float16, torch.bfloat16):
        return False
    head_dim = query_states.size(-1)
    if head_dim > 128 or head_dim % 8 != 0:
        return False
    if dropout < 0.0 or dropout >= 1.0:
        return False
    # cuDNN's dropout mask resolution is 1/16: a probability such as 0.1 is
    # rejected at runtime ("No available kernel. Aborting execution.") and,
    # under torch.compile, the fake-tensor call fails while tracing instead of
    # reaching apply_attention's try/except fallback.
    if dropout != 0.0 and abs(dropout * 16.0 - round(dropout * 16.0)) > 1e-9:
        return False
    try:
        major, _ = torch.cuda.get_device_capability(query_states.device)
    except Exception:
        return False
    return major >= 8


def _is_tracing_or_compiling() -> bool:
    '''True while tracing/exporting/compiling; tensor caches must not be used then.'''
    if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
        return True
    try:
        if torch.compiler.is_compiling():
            return True
    except Exception:
        pass
    return False


@lru_cache(maxsize=32)
def _cached_additive_causal_mask(tgt_len: int, src_len: int, dtype, device) -> torch.Tensor:
    # Build outside inference_mode so the cached constant can be reused from a
    # normal (grad-enabled) forward as well.
    with torch.inference_mode(False):
        causal = torch.tril(
            torch.ones((tgt_len, src_len), device=device, dtype=torch.bool),
            diagonal=src_len - tgt_len,
        ).view(1, 1, tgt_len, src_len)
        return torch.zeros((), dtype=dtype, device=device).masked_fill(~causal, float('-inf'))


def _additive_causal_mask(tgt_len: int, src_len: int, dtype, device) -> torch.Tensor:
    '''Right-bottom aligned additive causal mask [1, 1, tgt_len, src_len], dtype matching query.'''
    if _is_tracing_or_compiling():
        return _cached_additive_causal_mask.__wrapped__(tgt_len, src_len, dtype, device)
    return _cached_additive_causal_mask(tgt_len, src_len, dtype, device)


@lru_cache(maxsize=32)
def _cached_additive_sliding_window_mask(
    tgt_len: int, src_len: int, window_size: int, is_causal: bool, q_end: int, dtype, device
) -> torch.Tensor:
    '''Right-bottom aligned additive sliding-window mask [1, 1, tgt_len, src_len].

    Query position ``i`` is aligned to absolute position ``p = i + (q_end - tgt_len)``,
    where ``q_end`` is the absolute position of the last query + 1 (defaults to
    ``src_len``; differs from it for a static KV window whose buffer is longer than
    the logical sequence).
    Causal: keys ``j`` with ``p - window_size <= j <= p`` are kept.
    Non-causal: keys ``j`` with ``|p - j| <= window_size`` are kept.
    '''
    # Build outside inference_mode so the cached constant can be reused from a
    # normal (grad-enabled) forward as well.
    with torch.inference_mode(False):
        q_pos = torch.arange(tgt_len, device=device).unsqueeze(1) + (q_end - tgt_len)
        k_pos = torch.arange(src_len, device=device).unsqueeze(0)
        if is_causal:
            keep = (k_pos <= q_pos) & (k_pos >= q_pos - window_size)
        else:
            keep = (k_pos - q_pos).abs() <= window_size
        mask = torch.zeros((1, 1, tgt_len, src_len), device=device, dtype=dtype)
        return mask.masked_fill(~keep, float('-inf'))


def _additive_sliding_window_mask(
    tgt_len: int, src_len: int, window_size: int, is_causal: bool, q_end: int, dtype, device
) -> torch.Tensor:
    '''Sliding-window additive mask, cached like the causal mask.'''
    if _is_tracing_or_compiling():
        return _cached_additive_sliding_window_mask.__wrapped__(
            tgt_len, src_len, window_size, is_causal, q_end, dtype, device
        )
    return _cached_additive_sliding_window_mask(
        tgt_len, src_len, window_size, is_causal, q_end, dtype, device
    )


def validate_chunk_attention_params(
    chunk_size: Optional[int],
    chunk_window_size: Optional[int] = None,
    sink_chunks: int = 0,
) -> None:
    '''Validate chunk-wise causal attention parameters.

    ``chunk_size=None`` disables chunk attention. ``chunk_window_size`` and
    ``sink_chunks`` are chunk-level extras and require ``chunk_size``.
    '''
    if chunk_size is not None and (
        not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0
    ):
        raise ValueError(f'chunk_size must be a positive int or None, got {chunk_size!r}')
    if chunk_window_size is not None and (
        not isinstance(chunk_window_size, int)
        or isinstance(chunk_window_size, bool)
        or chunk_window_size < 0
    ):
        raise ValueError(
            f'chunk_window_size must be a non-negative int or None, got {chunk_window_size!r}'
        )
    if sink_chunks is not None and (
        not isinstance(sink_chunks, int) or isinstance(sink_chunks, bool) or sink_chunks < 0
    ):
        raise ValueError(f'sink_chunks must be a non-negative int, got {sink_chunks!r}')
    sink = 0 if sink_chunks is None else sink_chunks
    if chunk_size is None and (chunk_window_size is not None or sink > 0):
        raise ValueError('chunk_window_size and sink_chunks require chunk_size to be set')


@lru_cache(maxsize=32)
def _cached_additive_chunk_mask(
    tgt_len: int,
    src_len: int,
    chunk_size: int,
    window_size: Optional[int],
    chunk_window_size: Optional[int],
    sink_chunks: int,
    is_causal: bool,
    q_end: int,
    dtype,
    device,
) -> torch.Tensor:
    '''Additive mask combining chunk-causal and optional token/chunk-window constraints.

    Positions use the right-bottom alignment ``p = i + (q_end - tgt_len)`` for queries
    and ``j`` for keys. Chunks are ``position // chunk_size``; keys are kept only when
    their chunk index is ``<=`` the query's chunk index. With ``is_causal=True`` the
    token-level causal condition is applied on top (standard causal attention);
    ``is_causal=False`` keeps the inside of each chunk bidirectional.
    '''
    with torch.inference_mode(False):
        q_pos = torch.arange(tgt_len, device=device).unsqueeze(1) + (q_end - tgt_len)
        k_pos = torch.arange(src_len, device=device).unsqueeze(0)
        q_chunk = q_pos // chunk_size
        k_chunk = k_pos // chunk_size
        keep = k_chunk <= q_chunk
        if chunk_window_size is not None:
            recent = (q_chunk - k_chunk) <= chunk_window_size
            if sink_chunks > 0:
                recent = recent | (k_chunk < sink_chunks)
            keep = keep & recent
        if is_causal:
            keep = keep & (k_pos <= q_pos)
        if window_size is not None:
            if is_causal:
                keep = keep & (k_pos >= q_pos - window_size)
            else:
                keep = keep & ((k_pos - q_pos).abs() <= window_size)
        mask = torch.zeros((1, 1, tgt_len, src_len), device=device, dtype=dtype)
        return mask.masked_fill(~keep, float('-inf'))


def _additive_chunk_mask(
    tgt_len: int,
    src_len: int,
    chunk_size: int,
    window_size: Optional[int],
    chunk_window_size: Optional[int],
    sink_chunks: int,
    is_causal: bool,
    q_end: int,
    dtype,
    device,
) -> torch.Tensor:
    '''Chunk-wise causal additive mask, cached like the causal and window masks.'''
    if _is_tracing_or_compiling():
        return _cached_additive_chunk_mask.__wrapped__(
            tgt_len, src_len, chunk_size, window_size, chunk_window_size,
            sink_chunks, is_causal, q_end, dtype, device,
        )
    return _cached_additive_chunk_mask(
        tgt_len, src_len, chunk_size, window_size, chunk_window_size,
        sink_chunks, is_causal, q_end, dtype, device,
    )


def _expand_gqa_heads(key_states, value_states, num_q_heads: int):
    '''Copy [B, Hk, L, D] K/V to Hq heads (each KV head serves the consecutive Hq/Hk query heads).'''
    group = num_q_heads // key_states.shape[1]
    if group <= 1:
        return key_states, value_states
    return (
        key_states.repeat_interleave(group, dim=1),
        value_states.repeat_interleave(group, dim=1),
    )


def _apply_chunked_sdpa(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    chunk_size: int,
    is_causal: bool,
    dropout: float,
    sdpa_kwargs: dict,
) -> torch.Tensor:
    '''SDPA per query chunk against its allowed key prefix (no [L, L] mask).

    Used for plain chunk-causal attention (``is_causal=False``) and token-causal
    chunk attention (``is_causal=True``) when both sequences end at the same
    position. The query sequence is split at relative chunk boundaries; a query
    in chunk ``c`` sees keys with positions in chunks ``<= c`` (a prefix).
    '''
    tgt_len = query_states.size(-2)
    src_len = key_states.size(-2)
    offset = src_len - tgt_len
    outputs = []
    start = 0
    while start < tgt_len:
        chunk_id = (start + offset) // chunk_size
        end = min(tgt_len, (chunk_id + 1) * chunk_size - offset)
        key_end = min(src_len, (chunk_id + 1) * chunk_size)
        attn_mask = None
        if is_causal and end - start > 1:
            # Right-bottom aligned causal mask; for a chunk slice the last query
            # and the last key prefix position end on the same absolute index.
            attn_mask = _additive_causal_mask(
                end - start, key_end, query_states.dtype, query_states.device
            )
        outputs.append(
            F.scaled_dot_product_attention(
                query_states[:, :, start:end],
                key_states[:, :, :key_end],
                value_states[:, :, :key_end],
                attn_mask=attn_mask,
                is_causal=False,
                dropout_p=dropout,
                **sdpa_kwargs,
            )
        )
        start = end
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=-2)


# Floating-point mask classification cache: the 0/1-vs-additive probe reads
# mask.max()/min() on the host (a D2H sync). The same mask tensor object is
# typically reused by every attention layer of a forward pass (and by every
# decode step when the caller reuses the mask), so remember the answer per
# (tensor identity, in-place version, shape, dtype, device). A weak reference
# keeps ids from being recycled while cached and `_version` invalidates the
# entry on any in-place update.
_MASK_BINARY_CACHE: Dict[int, tuple] = {}
_MASK_BINARY_CACHE_MAX = 64


def _float_mask_is_binary(attention_mask: torch.Tensor) -> bool:
    '''Return True for a 0/1 float mask, False for an additive (e.g. -inf) mask.'''
    if _is_tracing_or_compiling():
        return bool(attention_mask.max() <= 1.0 and attention_mask.min() >= 0)
    try:
        key = id(attention_mask)
        version = attention_mask._version
        entry = _MASK_BINARY_CACHE.get(key)
        if entry is not None:
            ref, cached_version, cached_shape, cached_dtype, cached_device, binary = entry
            if (ref() is attention_mask and cached_version == version
                    and cached_shape == attention_mask.shape
                    and cached_dtype == attention_mask.dtype
                    and cached_device == attention_mask.device):
                return binary
        binary = bool(attention_mask.max() <= 1.0 and attention_mask.min() >= 0)
        if len(_MASK_BINARY_CACHE) >= _MASK_BINARY_CACHE_MAX:
            _MASK_BINARY_CACHE.clear()
        _MASK_BINARY_CACHE[key] = (
            weakref.ref(attention_mask), version, attention_mask.shape,
            attention_mask.dtype, attention_mask.device, binary,
        )
        return binary
    except Exception:
        return bool(attention_mask.max() <= 1.0 and attention_mask.min() >= 0)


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
    sink_chunks: int = 0,
    backend: str = "auto",
) -> AttentionOutput:
    ''' 
    Compute scaled dot-product attention.

    Performance notes (one kernel launch costs ~320 us here, so "fewer kernels" matters more than "less math"):

    1. **No mask for causal**: when `attention_mask is None` and `tgt_len > 1`, pass
       `is_causal=True` straight to SDPA and let the flash/mem-efficient backend deal with it; the old implementation
       always built an [L, L] mask with `torch.tril` first (16 MB and 2 launches at L=2048),
       and having a mask also prevents the backend from choosing the flash kernel.
    2. **Decode needs no mask**: with `tgt_len == 1` the single query sees all K, so a mask is a no-op.
    3. **GQA copies K/V by default**: `enable_gqa=True` hands the fewer-head K/V to SDPA's GQA path,
       but that only pays off when the backend has a fused GQA kernel; otherwise SDPA silently falls back to the math path (measured here
       bf16 `[2,8,2048,96]`:expand + causal 1.13 ms / 58 MB vs enable_gqa 11.47 ms /
       683 MB). Hence `MultiHeadAttention` defaults to `native_gqa=False`: expand first, then call SDPA.
    4. The mask dtype follows query (the old implementation built it from a python float, so an fp32 mask with bf16 inputs made
       SDPA raise RuntimeError, which was swallowed and fell through to the hand-written path, where the matmul then failed).

    Args:
        query_states (torch.Tensor): [B, Hq, L, D]
        key_states (torch.Tensor): [B, Hk, S, D] (Hk may be smaller than Hq, see enable_gqa)
        value_states (torch.Tensor): [B, Hk, S, D]
        attention_mask (torch.Tensor, optional): 2D padding mask [B, S] or an additive mask.
        output_attentions (bool, optional): whether to return attention weights (forces the hand-written path).
        is_causal (bool, optional): whether to apply the causal mask.
        dropout (float, optional): dropout probability.
        enable_gqa (bool, optional): hand K/V with fewer heads than queries to SDPA's native GQA.
        additive_mask (bool, optional): set True when `attention_mask` is known to be additive, skipping
            the "0/1 or additive" detection. That detection reads `mask.max()/min()` on the host (a D2H sync),
            which is illegal during CUDA Graph capture; the fixed-window decode mask comes from the cache, so the caller
            simply declares it additive.
        window_size (int, optional): Sliding-window size (maximum index distance). `None`
            means full attention. With `is_causal=True`, query `i` attends to keys
            `j in [i - window_size, i]` (so `window_size + 1` tokens including itself);
            otherwise `|i - j| <= window_size`. For `tgt_len != src_len` (chunked
            prefill / decode) queries are right-bottom aligned with keys, matching the
            causal-mask convention. The window mask is always materialized as an
            additive mask for SDPA (and the hand-written path).
        window_q_end (int, optional): Absolute position (one past) of the last query for
            sliding-window alignment. Defaults to `src_len`. A static KV window passes
            the cache's logical `seq_length` here because its buffer is longer than
            the valid prefix.
        chunk_size (int, optional): Chunk-wise causal attention chunk length in
            tokens. Queries in chunk `c = position // chunk_size` attend only to keys
            in chunks `<= c`; the inside of a chunk is bidirectional when
            `is_causal=False` (block-causal) and token-causal when `is_causal=True`.
            `None` disables chunking. Defaults to None.
        chunk_window_size (int, optional): Chunk-level sliding window (maximum chunk
            distance). Requires `chunk_size`; queries see keys in the last
            `chunk_window_size + 1` chunks (plus sink chunks). Independent from the
            token-level `window_size`, which still applies as a separate constraint.
        sink_chunks (int, optional): Number of initial chunks (chunks `0 .. n-1`) that
            every query can additionally attend to. Requires `chunk_size`. Defaults to 0.

    Returns:
        AttentionOutput: Object containing attention output and optional weights.
    '''
    if attention_mask is not None and attention_mask.numel() == 0:
        attention_mask = None

    tgt_len = query_states.size(-2)
    src_len = key_states.size(-2)

    validate_chunk_attention_params(chunk_size, chunk_window_size, sink_chunks)
    chunk = chunk_size
    chunk_window = chunk_window_size
    sink = 0 if sink_chunks is None else int(sink_chunks)
    if chunk is not None and chunk >= src_len:
        # All relative positions fall in chunk 0: every chunk-level constraint is a no-op.
        chunk = None
        chunk_window = None
        sink = 0

    # A window covering the whole key range degenerates to causal (is_causal=True)
    # or full attention (is_causal=False); let the existing fast paths handle it.
    window = None
    if window_size is not None:
        if window_size < 0:
            raise ValueError(f'window_size must be >= 0, got {window_size}')
        if window_size < src_len - 1:
            window = window_size
    q_end = src_len if window_q_end is None else window_q_end
    # Static caches align queries with the written prefix, not the allocated capacity.
    if window is None and is_causal and tgt_len > 1 and q_end != src_len:
        window = src_len

    # Under mixed precision K/V may be fp32 (projection layers / cache); unify to the query dtype so the backend accepts it
    if key_states.dtype != query_states.dtype:
        key_states = key_states.to(query_states.dtype)
    if value_states.dtype != query_states.dtype:
        value_states = value_states.to(query_states.dtype)

    # When the K/V head count is below query (GQA / MQA) and native GQA is not used, expand to the same head count first: otherwise SDPA
    # raises RuntimeError and falls back to the hand-written path (measured here: the math path is 4-10x slower).
    if not enable_gqa and key_states.shape[1] != query_states.shape[1]:
        key_states, value_states = _expand_gqa_heads(
            key_states, value_states, query_states.shape[1]
        )

    if attention_mask is not None:
        # 0/1 mask detection: bool/integer masks are 0/1 by convention, so they
        # need no host sync. Only float masks not declared additive need the
        # max/min probe that distinguishes 0/1 masks from additive ones. Classify
        # before the view() below so the cache key tracks the caller's tensor
        # (the same object is reused by every layer of a forward pass).
        mask_is_binary = (
            not attention_mask.dtype.is_floating_point
            and not attention_mask.dtype.is_complex
        )
        if not additive_mask and not mask_is_binary and attention_mask.dtype.is_floating_point:
            mask_is_binary = _float_mask_is_binary(attention_mask)

        # [B, L] (Session / HF style padding mask: 0 = padding) -> [B, 1, 1, L],
        # so it can broadcast against the causal mask [1, 1, L, L]. With B == 1 the result matches the old implicit broadcast;
        # with B > 1 the old code raised a shape error at `attention_mask + causal_mask`.
        if attention_mask.dim() == 2:
            attention_mask = attention_mask.view(
                attention_mask.size(0), 1, 1, attention_mask.size(-1)
            )

        if mask_is_binary:
            # 0 = masked -> -inf; 1 = keep -> 0. Build directly in the query
            # dtype; no scalar tensors and no extra cast/copy.
            keep = attention_mask != 0
            attention_mask = torch.zeros_like(keep, dtype=query_states.dtype).masked_fill_(
                ~keep, float('-inf')
            )
        elif attention_mask.dtype != query_states.dtype:
            # Match query dtype rather than forcing FP32, so mixed-precision graphs
            # (e.g. FP16 ONNX exports) stay type-consistent end-to-end.
            attention_mask = attention_mask.to(query_states.dtype)

    # ---- fast path: hand what the backend can take without building a mask ourselves ----
    # The goal is to let the flash / mem-efficient backend receive `is_causal=True` (no mask, fused kernel).
    # An explicit additive mask is needed in only two cases:
    #   (a) the caller supplied a mask;
    #   (b) causal with `tgt_len != src_len` (chunked prefill with cache) - backends disagree on the alignment
    #       convention when q_len != kv_len, so explicit right-bottom alignment is the safest.
    if backend not in ("torch", "auto", "sdpa"):
        raise ValueError(f"Unknown attention backend {backend!r}")
    if output_attentions and backend == "sdpa":
        raise ValueError("SDPA cannot return attention weights")
    if not output_attentions and backend != "torch":
        kwargs = {}
        if enable_gqa and _SUPPORTS_GQA_SDPA:
            kwargs['enable_gqa'] = True

        # Chunk fast path: one SDPA call per query chunk against its key prefix,
        # which avoids materializing the [L, L] additive mask. Only used when no
        # extra mask constraint (padding mask, token window, chunk window/sink,
        # attention weights) forces the general path.
        if (
            chunk is not None
            and chunk_window is None
            and sink == 0
            and attention_mask is None
            and window is None
            and q_end == src_len
            and tgt_len > 0
        ):
            try:
                output = _apply_chunked_sdpa(
                    query_states, key_states, value_states, chunk,
                    bool(is_causal), dropout, kwargs,
                )
                return AttentionOutput(output=output, attention_weights=None)
            except (RuntimeError, TypeError):
                pass

        chunk_mask = None
        if chunk is not None:
            chunk_mask = _additive_chunk_mask(
                tgt_len, src_len, chunk, window, chunk_window, sink, bool(is_causal),
                q_end, query_states.dtype, query_states.device,
            )

        needs_explicit_mask = attention_mask is not None or chunk_mask is not None or (
            bool(is_causal) and tgt_len > 1 and src_len != tgt_len
        ) or window is not None

        def _sdpa_call():
            if chunk_mask is not None:
                # The chunk mask already folds the token-level causal and window
                # constraints, so no extra causal/window mask is added here.
                attn_mask = chunk_mask if attention_mask is None else attention_mask + chunk_mask
                return F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=attn_mask,
                    is_causal=False,
                    dropout_p=dropout,
                    **kwargs,
                )
            if needs_explicit_mask:
                attn_mask = attention_mask
                if window is not None:
                    win = _additive_sliding_window_mask(
                        tgt_len, src_len, window, bool(is_causal), q_end,
                        query_states.dtype, query_states.device,
                    )
                    attn_mask = win if attn_mask is None else attn_mask + win
                elif is_causal and tgt_len > 1:
                    causal = _additive_causal_mask(
                        tgt_len, src_len, query_states.dtype, query_states.device
                    )
                    attn_mask = causal if attn_mask is None else attn_mask + causal
                return F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=attn_mask,
                    is_causal=False,
                    dropout_p=dropout,
                    **kwargs,
                )
            # tgt_len == 1 (decode) needs no mask; pure prefill uses is_causal.
            use_causal_flag = bool(is_causal) and tgt_len > 1 and src_len == tgt_len
            return F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=None,
                is_causal=use_causal_flag,
                dropout_p=dropout,
                **kwargs,
            )

        try:
            if _cudnn_sdpa_eligible(query_states, dropout):
                try:
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        output = _sdpa_call()
                except (RuntimeError, TypeError):
                    # cuDNN has no kernel for this shape; keep the fast SDPA
                    # path with the default backend order instead of dropping
                    # to the hand-written attention below.
                    output = _sdpa_call()
            else:
                output = _sdpa_call()
            return AttentionOutput(output=output, attention_weights=None)
        except (RuntimeError, TypeError):
            if backend == "sdpa":
                raise

    # ---- hand-written path: attention weights are needed, or the backend rejected the call above ----
    if key_states.shape[1] != query_states.shape[1]:
        key_states, value_states = _expand_gqa_heads(
            key_states, value_states, query_states.shape[1]
        )

    chunk_mask = None
    if chunk is not None:
        chunk_mask = _additive_chunk_mask(
            tgt_len, src_len, chunk, window, chunk_window, sink, bool(is_causal),
            q_end, query_states.dtype, query_states.device,
        )

    if chunk_mask is not None:
        attention_mask = chunk_mask if attention_mask is None else attention_mask + chunk_mask
    else:
        if window is None and is_causal and tgt_len > 1:
            causal = _additive_causal_mask(
                tgt_len, src_len, query_states.dtype, query_states.device
            )
            attention_mask = causal if attention_mask is None else attention_mask + causal

        if window is not None:
            win = _additive_sliding_window_mask(
                tgt_len, src_len, window, bool(is_causal), q_end,
                query_states.dtype, query_states.device,
            )
            attention_mask = win if attention_mask is None else attention_mask + win

    d_k = query_states.size(-1)
    scores = torch.matmul(query_states, key_states.transpose(-2, -1)) / math.sqrt(d_k)

    if attention_mask is not None:
        scores = scores + attention_mask.to(scores.dtype)
    if attention_mask is not None:
        empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
        attention_weights = torch.softmax(scores.masked_fill(empty, 0), dim=-1).masked_fill(empty, 0)
    else:
        attention_weights = torch.softmax(scores, dim=-1)

    if dropout > 0.0:
        attention_weights = F.dropout(attention_weights, p=dropout)
    output = torch.matmul(attention_weights, value_states)

    return AttentionOutput(output=output, attention_weights=attention_weights if output_attentions else None)
