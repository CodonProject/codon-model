from codon import *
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


def _expand_gqa_heads(key_states, value_states, num_q_heads: int):
    '''Copy [B, Hk, L, D] K/V to Hq heads (each KV head serves the consecutive Hq/Hk query heads).'''
    group = num_q_heads // key_states.shape[1]
    if group <= 1:
        return key_states, value_states
    return (
        key_states.repeat_interleave(group, dim=1),
        value_states.repeat_interleave(group, dim=1),
    )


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

    Returns:
        AttentionOutput: Object containing attention output and optional weights.
    '''
    if attention_mask is not None and attention_mask.numel() == 0:
        attention_mask = None

    tgt_len = query_states.size(-2)
    src_len = key_states.size(-2)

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
    if not output_attentions:
        needs_explicit_mask = attention_mask is not None or (
            bool(is_causal) and tgt_len > 1 and src_len != tgt_len
        )
        kwargs = {}
        if enable_gqa and _SUPPORTS_GQA_SDPA:
            kwargs['enable_gqa'] = True

        def _sdpa_call():
            if needs_explicit_mask:
                attn_mask = attention_mask
                if is_causal and tgt_len > 1:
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
            pass

    # ---- hand-written path: attention weights are needed, or the backend rejected the call above ----
    if key_states.shape[1] != query_states.shape[1]:
        key_states, value_states = _expand_gqa_heads(
            key_states, value_states, query_states.shape[1]
        )

    if attention_mask is None and is_causal and tgt_len > 1:
        attention_mask = _additive_causal_mask(
            tgt_len, src_len, query_states.dtype, query_states.device
        )

    d_k = query_states.size(-1)
    scores = torch.matmul(query_states, key_states.transpose(-2, -1)) / math.sqrt(d_k)

    if attention_mask is not None:
        scores = scores + attention_mask.to(scores.dtype)
    attention_weights = torch.softmax(scores, dim=-1)

    if dropout > 0.0:
        attention_weights = F.dropout(attention_weights, p=dropout)
    output = torch.matmul(attention_weights, value_states)

    return AttentionOutput(output=output, attention_weights=attention_weights)
