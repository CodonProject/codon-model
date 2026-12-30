from typing import Any, Dict, Optional, Tuple
import torch


class BasicLayerCache:
    @property
    def seq_length(self) -> int:
        raise NotImplementedError
    
    def update(self, *args, **kwargs) -> Any:
        raise NotImplementedError
    
    def reset(self) -> None:
        raise NotImplementedError
    
    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'BasicLayerCache':
        raise NotImplementedError


class _GrowingBuffer:
    '''Append-only logical tensor backed by an exponentially growing pre-allocated buffer.

    Replaces repeated ``torch.cat([cached, new], dim=...)`` (which reallocates and
    copies the whole cache every step, O(L^2) total during decoding) with a
    view into a buffer that doubles when full.  ``value`` always exposes only
    the logical (written) prefix, matching the shapes callers saw before.
    '''

    def __init__(self, concat_dim: int, grow_factor: float = 2.0, min_grow: int = 64):
        self.concat_dim = int(concat_dim)
        self.grow_factor = float(grow_factor)
        self.min_grow = int(min_grow)
        self.buf: Optional[torch.Tensor] = None
        self.length: int = 0

    @property
    def value(self) -> Optional[torch.Tensor]:
        if self.buf is None:
            return None
        return self.buf.narrow(self.concat_dim, 0, self.length)

    def append(self, new: torch.Tensor) -> torch.Tensor:
        new = new.detach()
        if self.buf is None:
            n = new.shape[self.concat_dim]
            shape = list(new.shape)
            shape[self.concat_dim] = max(n, self.min_grow)
            self.buf = torch.empty(shape, dtype=new.dtype, device=new.device)
            self.length = 0
        else:
            if self.buf.device != new.device:
                self.buf = self.buf.to(device=new.device)
            promoted = torch.promote_types(self.buf.dtype, new.dtype)
            if promoted != self.buf.dtype:
                self.buf = self.buf.to(dtype=promoted)

        n = new.shape[self.concat_dim]
        need = self.length + n
        cap = self.buf.shape[self.concat_dim]
        if need > cap:
            grown = max(int(cap * self.grow_factor), cap + self.min_grow)
            shape = list(self.buf.shape)
            shape[self.concat_dim] = max(need, grown)
            new_buf = torch.empty(shape, dtype=self.buf.dtype, device=self.buf.device)
            if self.length > 0:
                new_buf.narrow(self.concat_dim, 0, self.length).copy_(
                    self.buf.narrow(self.concat_dim, 0, self.length)
                )
            self.buf = new_buf

        if n > 0:
            with torch.no_grad():
                self.buf.narrow(self.concat_dim, self.length, n).copy_(new)
            self.length = need
        return self.value

    def to(self, device: torch.device = None, dtype: Optional[torch.dtype] = None) -> None:
        if self.buf is not None:
            self.buf = self.buf.to(device=device, dtype=dtype)

    def reset(self) -> None:
        self.buf = None
        self.length = 0


class KVLayerCache(BasicLayerCache):
    '''KV cache for standard MHA/GQA (K and V stored separately)

    Backed by an exponentially growing pre-allocated buffer: each decode step writes the new K/V into
    the tail slice of the existing buffer, instead of `torch.cat`, which reallocates and copies the whole K/V every step.

    `self.k` / `self.v` are always views of the logical length `[..., :seq_length, ...]`, with shapes identical to the old
    cat version, so callers (`MultiHeadAttention.forward` etc.) need no changes.

    Why it matters: during decode every layer updates the cache every step, and `torch.cat`'s copy volume grows linearly with
    sequence length (O(L^2) in total); pre-allocation + doubling growth copies O(L) in total and also saves one
    cudaMalloc/free per step (a kernel launch here costs ~0.32 ms, and an allocation is not cheap either).

    Growth policy: when more capacity is needed, take `max(2 * capacity, capacity + min_grow)`,
    matching Python list amortisation; `min_grow` avoids repeated growth for small prefills.
    '''
    def __init__(self, grow_factor: float = 2.0, min_grow: int = 64):
        self.k: Optional[torch.Tensor] = None
        self.v: Optional[torch.Tensor] = None
        self._k_buf: Optional[torch.Tensor] = None
        self._v_buf: Optional[torch.Tensor] = None
        self._len: int = 0
        self._total_len: int = 0
        self._cap: int = 0
        self._dim: int = 2
        self.grow_factor = float(grow_factor)
        self.min_grow = int(min_grow)
        self._static = False
        self._static_capacity = None
        self._mask_buf: Optional[torch.Tensor] = None
        self._mask_len: int = 0

    @property
    def is_static(self) -> bool:
        '''Whether fixed-window mode is on (`k`/`v` return a view of the whole capacity).'''
        return self._static

    def enable_static_window(self, capacity: Optional[int] = None) -> 'KVLayerCache':
        '''
        Switch to **fixed-shape decode window** mode, for CUDA Graph use.

        In normal mode `self.k/self.v` are views of length `seq_length` that grow by one per decode step,
        so the shape changes every step -> impossible to capture. In fixed-window mode:
        - `k`/`v` always return a view of the whole capacity `[..., capacity, ...]` (shape constant);
        - invalid positions are masked by the additive mask from `attention_mask()`;
        - call `set_length(pos)` before each forward to move the write pointer (outside the graph).

        Args:
            capacity: desired capacity; when given, the buffer is grown to at least this size first.

        Returns:
            KVLayerCache: self.
        '''
        if capacity is not None:
            if type(capacity) is not int or capacity <= 0:
                raise ValueError("capacity must be a positive integer")
            self._static_capacity = max(capacity, self._len)
        self._static = True
        if capacity is not None and self._k_buf is not None:
            target = max(int(capacity), self._len)
            if target != self._cap:
                self._resize(target)
        # Fixed-window mode never trims, so the absolute position and the buffer
        # length are the same again.
        self._total_len = self._len
        self._sync_views()
        return self

    def _resize(self, target: int) -> None:
        '''Reallocate the buffer to exactly `target` positions (keeping the written prefix).'''
        target = max(int(target), self._len)
        if target == self._cap:
            return
        for name, src_buf in (('_k_buf', self._k_buf), ('_v_buf', self._v_buf)):
            shape = list(src_buf.shape)
            shape[self._dim] = target
            new_buf = torch.zeros(shape, dtype=src_buf.dtype, device=src_buf.device)
            if self._len > 0:
                new_buf.narrow(self._dim, 0, self._len).copy_(
                    src_buf.narrow(self._dim, 0, self._len)
                )
            setattr(self, name, new_buf)
        self._cap = target

    def set_length(self, length: int) -> None:
        '''Set the logical length to `length` (used in fixed-window mode to align the write pointer to a position).'''
        self._len = int(length)
        self._total_len = self._len
        # Keep the incremental mask state consistent with the rewind: positions past the
        # new length must be masked again, and `_mask_len` must not claim them as valid
        # (CUDA Graph capture warm-up rewinds the length between runs without replaying
        # the Python-side mask bookkeeping).
        if self._mask_buf is not None:
            cap = self._mask_buf.shape[-1]
            valid = max(0, min(self._len, cap))
            if valid < self._mask_len:
                self._mask_buf[..., valid:self._mask_len] = float('-inf')
                self._mask_len = valid
        self._sync_views()

    def attention_mask(self) -> torch.Tensor:
        '''
        In fixed-window mode the additive attention mask passed to attention is `[1, 1, 1, capacity]`:
        the first `seq_length` positions are 0 and the rest are `-inf`.

        The mask is written in place (no reallocation), so it can be refreshed every step outside the graph.
        '''
        if self._k_buf is None:
            raise RuntimeError('attention_mask() called before the cache has any content')
        cap = self._k_buf.shape[self._dim]
        if (
            self._mask_buf is None
            or self._mask_buf.shape[-1] != cap
            or self._mask_buf.device != self._k_buf.device
            or self._mask_buf.dtype != self._k_buf.dtype
        ):
            self._mask_buf = torch.full(
                (1, 1, 1, cap), float('-inf'),
                dtype=self._k_buf.dtype, device=self._k_buf.device,
            )
            self._mask_len = 0
        # Update only the range whose validity changed instead of refilling the
        # whole capacity every decode step (a capacity-sized kernel each step).
        valid = max(0, min(self._len, cap))
        prev = self._mask_len
        if valid > prev:
            self._mask_buf[..., prev:valid] = 0.0
        elif valid < prev:
            self._mask_buf[..., valid:prev] = float('-inf')
        self._mask_len = valid
        return self._mask_buf

    @property
    def seq_length(self) -> int:
        '''Absolute number of tokens seen (position of the next token).'''
        return self._total_len

    @property
    def retained_length(self) -> int:
        '''Number of positions currently kept in the buffer (`<= seq_length` when a window trims).'''
        return self._len

    @property
    def capacity(self) -> int:
        '''Sequence-length capacity of the current pre-allocated buffer (>= seq_length).'''
        return self._cap

    def _grow(self, need: int) -> None:
        grown = max(int(self._cap * self.grow_factor), self._cap + self.min_grow)
        cap = max(need, grown)
        if cap <= self._cap:
            return
        k_buf, v_buf = self._k_buf, self._v_buf
        for name, src_buf in (('_k_buf', k_buf), ('_v_buf', v_buf)):
            shape = list(src_buf.shape)
            shape[self._dim] = cap
            new_buf = torch.empty(shape, dtype=src_buf.dtype, device=src_buf.device)
            if self._len > 0:
                new_buf.narrow(self._dim, 0, self._len).copy_(
                    src_buf.narrow(self._dim, 0, self._len)
                )
            setattr(self, name, new_buf)
        self._cap = cap
        self._sync_views()

    def _sync_views(self) -> None:
        if self._k_buf is None:
            self.k = None
            self.v = None
            return
        if self._static:
            self.k = self._k_buf
            self.v = self._v_buf
            return
        self.k = self._k_buf.narrow(self._dim, 0, self._len)
        self.v = self._v_buf.narrow(self._dim, 0, self._len)

    def update(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        dim: int = 2,
        window_size: Optional[int] = None,
        chunk_size: Optional[int] = None,
        chunk_window_size: Optional[int] = None,
        sink_chunks: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        '''Append `k_new`/`v_new` along `dim` and return the cached K/V views.

        When `window_size` is given (sliding-window attention) the cache keeps only the
        tokens that the *current and future* queries can still attend to: the previous
        `window_size` tokens plus all `n` newly appended tokens. The buffer is compacted
        in place, so decode cost stays `O(window_size)` instead of growing with the
        sequence. `seq_length` still reports the absolute token count.

        For chunk-wise attention, `chunk_size` keeps the retained suffix aligned to
        chunk boundaries. With `chunk_window_size`, only the current chunk plus the
        previous `chunk_window_size` chunks (and all newly appended tokens) are kept.
        When `sink_chunks > 0` no cache trimming is done: the sink chunks at the start
        of the sequence stay addressable so the chunk mask can expose them.
        '''
        if window_size is not None:
            window_size = int(window_size)
            if window_size < 0:
                raise ValueError(f'window_size must be >= 0, got {window_size}')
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
        sink_chunks = 0 if sink_chunks is None else sink_chunks
        if chunk_size is None and (chunk_window_size is not None or sink_chunks > 0):
            raise ValueError('chunk_window_size and sink_chunks require chunk_size to be set')
        n = k_new.shape[dim]
        if n == 0:
            return self.k, self.v

        if self._k_buf is None:
            self._dim = dim
            self._len = 0
            self._total_len = 0
            self._cap = 0
            cap = self._static_capacity or max(n, self.min_grow)
            k_shape = list(k_new.shape)
            k_shape[dim] = cap
            v_shape = list(v_new.shape)
            v_shape[dim] = cap
            # Static views expose the whole window. Uninitialized NaNs survive masking.
            allocate = torch.zeros if self._static else torch.empty
            self._k_buf = allocate(k_shape, dtype=k_new.dtype, device=k_new.device)
            self._v_buf = allocate(v_shape, dtype=v_new.dtype, device=v_new.device)
            self._cap = cap
        else:
            if self._k_buf.device != k_new.device or self._k_buf.dtype != k_new.dtype:
                self.to(k_new.device, k_new.dtype)

        need = self._len + n
        if need > self._cap:
            if self._static:
                # a fixed window forbids reallocation: a shape change invalidates the graph.
                raise RuntimeError(
                    f'static KV window overflow: need {need} > capacity {self._cap}'
                )
            self._grow(need)

        # Caches are for inference: as in the old implementation, writes carry no gradient graph.
        with torch.no_grad():
            self._k_buf.narrow(self._dim, self._len, n).copy_(k_new)
            self._v_buf.narrow(self._dim, self._len, n).copy_(v_new)
        self._len = need
        self._total_len += n
        # Sink chunks live at the start of the sequence; trimming the buffer would
        # shift their absolute positions, so sink mode keeps the full cache.
        protect_sinks = (
            chunk_size is not None and chunk_window_size is not None and sink_chunks > 0
        )
        if not self._static and not protect_sinks:
            keep_from_candidates = []
            if window_size is not None:
                keep_from_candidates.append(
                    max(0, self._total_len - (window_size + n))
                )
            if chunk_size is not None and chunk_window_size is not None:
                old_total = self._total_len - n
                start_chunk = max(0, old_total // chunk_size - chunk_window_size)
                keep_from_candidates.append(start_chunk * chunk_size)
            if keep_from_candidates:
                keep_from = min(keep_from_candidates)
                if chunk_size is not None:
                    # Keep the retained suffix aligned to a chunk boundary so the
                    # relative chunk indices in attention masks stay valid.
                    keep_from = (keep_from // chunk_size) * chunk_size
                keep = self._total_len - keep_from
                if keep < self._len:
                    start = self._len - keep
                    with torch.no_grad():
                        for buf in (self._k_buf, self._v_buf):
                            moved = buf.narrow(self._dim, start, keep).clone()
                            buf.narrow(self._dim, 0, keep).copy_(moved)
                    self._len = keep
        self._sync_views()
        return self.k, self.v

    def reset(self):
        self.k = None
        self.v = None
        self._k_buf = None
        self._v_buf = None
        self._len = 0
        self._total_len = 0
        self._cap = 0
        self._mask_buf = None
        self._mask_len = 0

    def to(self, device: torch.device = None, dtype: Optional[torch.dtype] = None) -> 'KVLayerCache':
        # Support dtype-only calls such as `cache.to(torch.float64)`
        if isinstance(device, torch.dtype):
            device, dtype = None, device
        if self._k_buf is not None:
            self._k_buf = self._k_buf.to(device=device, dtype=dtype)
            self._v_buf = self._v_buf.to(device=device, dtype=dtype)
            self._mask_buf = None
            self._mask_len = 0
            self._sync_views()
        return self


class TensorLayerCache(BasicLayerCache):
    '''Single-tensor cache. Suits MLA (kv_latent) and the optimised KEV (a single KV matrix)'''
    def __init__(self, concat_dim: int = 1):
        self.concat_dim = concat_dim
        self._buf = _GrowingBuffer(concat_dim)

    @property
    def tensor(self) -> Optional[torch.Tensor]:
        return self._buf.value
    
    @property
    def seq_length(self) -> int:
        return self._buf.length
    
    def update(self, tensor_new: torch.Tensor) -> torch.Tensor:
        return self._buf.append(tensor_new)
    
    def reset(self):
        self._buf.reset()

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'TensorLayerCache':
        self._buf.to(device, dtype)
        return self


class FourierLayerCache(BasicLayerCache):
    '''Fourier Mixing specific cache (conv state + V cache + G cache)'''
    def __init__(self):
        self.conv_state: Optional[torch.Tensor] = None
        self._v_buf = _GrowingBuffer(concat_dim=2)
        self._g_buf = _GrowingBuffer(concat_dim=2)

    @property
    def v_cache(self) -> Optional[torch.Tensor]:
        return self._v_buf.value

    @property
    def g_cache(self) -> Optional[torch.Tensor]:
        return self._g_buf.value

    @property
    def seq_length(self) -> int:
        return self._v_buf.length

    def update(self, new_conv_state: torch.Tensor, v_new: torch.Tensor, g_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.conv_state = new_conv_state.detach()
        v_cache = self._v_buf.append(v_new)
        g_cache = self._g_buf.append(g_new)
        return self.conv_state, v_cache, g_cache

    def reset(self):
        self.conv_state = None
        self._v_buf.reset()
        self._g_buf.reset()

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'FourierLayerCache':
        if self.conv_state is not None:
            self.conv_state = self.conv_state.to(device=device, dtype=dtype)
        self._v_buf.to(device, dtype)
        self._g_buf.to(device, dtype)
        return self


class LinearAttentionLayerCache(BasicLayerCache):
    '''
    Linear attention (Linear Attention / Mamba / Recurrent) cache.

    The linear-attention cache is a fixed-size state matrix rather than a variable-length K/V concat:
        numerator  S_t = S_{t-1} + K_t^T * V_t          [Batch, Head, D_k, D_v]
        normalize  z_t = z_{t-1} + sum(K_t, dim=-1)     [Batch, Head, D_k]  (optional, normalisation for the elu+1 kernel)
    '''
    def __init__(self):
        self.state: Optional[torch.Tensor] = None    # numerator [B, H, Dk, Dv]
        self.norm_state: Optional[torch.Tensor] = None  # normalize z [B, H, Dk]
        self._seq_len = 0

    @property
    def seq_length(self) -> int:
        return self._seq_len

    def update(
        self,
        state_increment: torch.Tensor,
        steps: int = 1,
        norm_increment: torch.Tensor = None,
    ) -> torch.Tensor:
        '''
        Accumulate the linear-attention state.

        Args:
            state_increment: numerator increment [B, H, Dk, Dv].
            steps: number of tokens advanced this step (default 1, used for seq_length accounting).
            norm_increment: normalisation z increment [B, H, Dk]; None means no normalisation denominator.
        '''
        if self.state is None:
            self.state = state_increment.detach()
        else:
            if self.state.device != state_increment.device:
                self.to(state_increment.device)
            self.state = self.state + state_increment

        if norm_increment is not None:
            if self.norm_state is None:
                self.norm_state = norm_increment.detach()
            else:
                if self.norm_state.device != norm_increment.device:
                    self.norm_state = self.norm_state.to(norm_increment.device)
                self.norm_state = self.norm_state + norm_increment

        self._seq_len += steps
        return self.state

    def reset(self):
        self.state = None
        self.norm_state = None
        self._seq_len = 0

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'LinearAttentionLayerCache':
        if self.state is not None:
            self.state = self.state.to(device=device, dtype=dtype)
        if self.norm_state is not None:
            self.norm_state = self.norm_state.to(device=device, dtype=dtype)
        return self


class GatedDeltaAttentionLayerCache(BasicLayerCache):
    '''
    Fixed-size state cache for GatedDeltaNet.

    Unlike LinearAttentionLayerCache, the delta rule forgets before writing:
    S = S·exp(g) + k^T(β(v − k^T S)); it is not an additive accumulation and needs no normalisation denominator,
    but it does need the history of three depthwise short convs.
    '''
    def __init__(self, state=None, conv_state=None, seq_len=0):
        self.state = state          # [B, H, Dk, Dv] delta-rule state with forgetting
        self.conv_state = conv_state  # (cq, ck, cv), each [B, D, conv_size-1]
        self._seq_len = seq_len

    @classmethod
    def from_payload(cls, payload, seq_len=0):
        '''Build the cache from the prefill payload state for subsequent decoding.'''
        return cls(state=payload['state'], conv_state=payload['conv_state'], seq_len=seq_len)

    @property
    def seq_length(self) -> int:
        return self._seq_len

    def update(self, state, conv_state, steps=1):
        '''Overwrite semantics: the recurrent state and conv history are replaced wholesale, not accumulated.'''
        self.state = state.detach()
        self.conv_state = tuple(c.detach() for c in conv_state)
        self._seq_len += steps
        return self.state

    def reset(self):
        self.state = None
        self.conv_state = None
        self._seq_len = 0

    def to(self, device, dtype=None):
        if self.state is not None:
            self.state = self.state.to(device=device, dtype=dtype)
        if self.conv_state is not None:
            self.conv_state = tuple(c.to(device=device, dtype=dtype) for c in self.conv_state)
        return self


class KimiDeltaAttentionLayerCache(GatedDeltaAttentionLayerCache):
    '''
    Fixed-size state cache for Kimi DeltaNet (KDA).

    The state layout is identical to GatedDeltaAttentionLayerCache:
      - state: [B, H, Dk, Dv] delta-rule state with forgetting;
      - conv_state: (cq, ck, cv), the histories of three depthwise short convs.

    KDA differs from GDN only in that the decay is a per-channel diagonal instead of a per-head scalar; the state itself has the same shape,
    so this class inherits that implementation directly (from_payload / update / reset / to are all reused).
    Inheriting also lets exp_loop._payload_to_cache reuse the same isinstance dispatch.
    '''


class HCALayerCache(BasicLayerCache):
    def __init__(self, fp4_storage: bool = True):
        self.fp4_storage = fp4_storage
        self._q_buf = _GrowingBuffer(concat_dim=1)
        self._min_buf = _GrowingBuffer(concat_dim=1)
        self._scale_buf = _GrowingBuffer(concat_dim=1)
        self._raw_buf = _GrowingBuffer(concat_dim=1)
        self._seq_blocks = 0

    @property
    def quantized(self) -> Optional[torch.Tensor]:
        return self._q_buf.value

    @property
    def min_val(self) -> Optional[torch.Tensor]:
        return self._min_buf.value

    @property
    def scale(self) -> Optional[torch.Tensor]:
        return self._scale_buf.value

    @property
    def raw_tensor(self) -> Optional[torch.Tensor]:
        return self._raw_buf.value

    @property
    def seq_length(self) -> int:
        return self._seq_blocks

    def update_raw(self, tensor_new: torch.Tensor) -> torch.Tensor:
        raw = self._raw_buf.append(tensor_new)
        self._seq_blocks = self._raw_buf.length
        return raw

    def update_fp4(self, quantized: torch.Tensor, min_val: torch.Tensor, scale: torch.Tensor, num_blocks: int):
        first = self._q_buf.buf is None
        q = self._q_buf.append(quantized)
        m = self._min_buf.append(min_val)
        s = self._scale_buf.append(scale)
        if first:
            self._seq_blocks = num_blocks
        else:
            self._seq_blocks += num_blocks
        return q, m, s

    def reset(self):
        self._q_buf.reset()
        self._min_buf.reset()
        self._scale_buf.reset()
        self._raw_buf.reset()
        self._seq_blocks = 0

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'HCALayerCache':
        if self._q_buf.buf is not None:
            self._q_buf.to(device=device)
            self._min_buf.to(device=device, dtype=dtype)
            self._scale_buf.to(device=device, dtype=dtype)
        if self._raw_buf.buf is not None:
            self._raw_buf.to(device=device, dtype=dtype)
        return self

    
class CSALayerCache(BasicLayerCache):
    def __init__(self):
        self._buf = _GrowingBuffer(concat_dim=1)

    @property
    def kv_blocks(self) -> Optional[torch.Tensor]:
        return self._buf.value

    @property
    def seq_length(self) -> int:
        return self._buf.length
    
    def update(self, new_kv_blocks: torch.Tensor) -> torch.Tensor:
        return self._buf.append(new_kv_blocks)
    
    def reset(self):
        self._buf.reset()

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'CSALayerCache':
        self._buf.to(device, dtype)
        return self


class ModelCache:
    '''
    Model-level container for per-layer caches.

    Keys are model-defined: flat stacks use integer layer indices, while grouped
    models (for example :class:`codon.exp.block.hyper_lastest.HyperStack`) use
    tuples such as ``(block_index, sublayer_index)``.  A model accepts a
    ``ModelCache`` that is empty or only partially filled, creates missing
    entries in place, and returns the same object from ``forward``.  Passing
    ``None`` as ``past_key_values`` disables caching; ``alloc_cache()`` on a
    model returns a ready-to-use ``ModelCache``.
    '''

    def __init__(self):
        self.layer_caches: Dict[Any, Any] = {}
        self.device: Optional[torch.device] = None

    @property
    def seq_length(self) -> int:
        for cache in self.layer_caches.values():
            if cache is not None:
                return cache.seq_length
        return 0

    def __len__(self) -> int:
        return len(self.layer_caches)

    def __contains__(self, layer_idx: Any) -> bool:
        return layer_idx in self.layer_caches

    def keys(self):
        return self.layer_caches.keys()

    def values(self):
        return self.layer_caches.values()

    def items(self):
        return self.layer_caches.items()

    def __getitem__(self, layer_idx: Any) -> Optional[Any]:
        return self.layer_caches.get(layer_idx, None)

    def __setitem__(self, layer_idx: Any, cache: Any):
        if cache is None:
            self.layer_caches.pop(layer_idx, None)
            return
        if self.device is not None:
            cache.to(self.device)
        self.layer_caches[layer_idx] = cache

    def reset(self):
        for c in self.layer_caches.values():
            if c is not None:
                c.reset()

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'ModelCache':
        self.device = device
        for k, v in self.layer_caches.items():
            if v is not None:
                self.layer_caches[k] = v.to(device, dtype)
        return self


def build_cache(layer: object) -> BasicLayerCache:
    '''
    Create the matching KV cache from the layer's mechanism features.

    - MultiHeadFourier → FourierLayerCache
    - MultiHeadAttentionKEV → TensorLayerCache(concat_dim=2)
    - MLA(kv_lora_rank > 0)→ TensorLayerCache(concat_dim=1)
    - HCA(use_hca)→ HCALayerCache
    - CSA(use_csa)→ CSALayerCache
    - standard MHA / GQA (plain MultiHeadAttention and every legacy mode) -> KVLayerCache
    - BasicLinearAttention → LinearAttentionLayerCache

    Note: to avoid a module-level import cycle with codon.block.attention, this function imports the
    concrete attention types lazily instead of at module top level.
    '''
    if hasattr(layer, 'module'):
        layer = layer.module

    # 1) attribute routing (first): MLA/HCA/CSA features are detectable straight from attributes
    if getattr(layer, 'use_hca', False):
        return HCALayerCache(fp4_storage=getattr(layer, 'hca_fp4_storage', True))
    if getattr(layer, 'use_csa', False):
        return CSALayerCache()
    if getattr(layer, 'kv_lora_rank', 0) > 0:
        return TensorLayerCache(concat_dim=1)

    # 2) declarative routing: prefer a cache_type() class method overridden by the layer (not the contract default).
    #    Lets BasicAttention mechanisms declare their own cache type (e.g. linear attention -> LinearAttentionLayerCache).
    declared = getattr(type(layer), 'cache_type', None)
    if declared is not None:
        from codon.block.attention.base import BasicAttention as _BasicAttn
        declared_type = declared()
        if issubclass(type(layer), _BasicAttn) and declared_type is not BasicLayerCache:
            if declared_type is LinearAttentionLayerCache:
                return LinearAttentionLayerCache()
            return declared_type()

    # 3) type routing (last): standard MHA/GQA / KEV / Fourier
    from codon.block.attention.mha import MultiHeadAttention as _MHA
    from codon.block.attention._legacy import MultiHeadAttentionLegacy as _Legacy
    from codon.block.attention._legacy import MultiHeadAttentionKEV as _KEV
    from codon.block.fourier import MultiHeadFourier as _MHF

    if isinstance(layer, _KEV):
        return TensorLayerCache(concat_dim=2)
    if isinstance(layer, _MHF):
        return FourierLayerCache()
    if isinstance(layer, _MHA):
        return KVLayerCache()
    if isinstance(layer, _Legacy):
        # legacy multi-mechanism instance: no hca/csa/lora features means the standard MHA/GQA branch
        return KVLayerCache()

    raise TypeError(f'Unsupported layer type for cache creation: {type(layer).__name__}')


def build_layer_cache(layer: object) -> Optional[Any]:
    '''
    Allocate the cache owned by one stack layer.

    A layer may provide its own ``alloc_cache()``; otherwise its ``attn`` module
    is routed through :func:`build_cache`.  Returns ``None`` for layers that do
    not expose either hook.
    '''
    alloc = getattr(layer, 'alloc_cache', None)
    if callable(alloc):
        return alloc()
    attn = getattr(layer, 'attn', None)
    if attn is None:
        return None
    return build_cache(attn)


def ensure_cache_entry(cache: ModelCache, key: Any, layer: object) -> Optional[Any]:
    '''Return ``cache[key]``, allocating and storing it in place if it is missing.'''
    entry = cache[key]
    if entry is None:
        entry = build_layer_cache(layer)
        if entry is not None:
            cache[key] = entry
    return entry
