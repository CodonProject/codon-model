from codon import *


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
        self._cap: int = 0
        self._dim: int = 2
        self.grow_factor = float(grow_factor)
        self.min_grow = int(min_grow)
        self._static = False
        self._mask_buf: Optional[torch.Tensor] = None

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
        self._static = True
        if capacity is not None and self._k_buf is not None:
            target = max(int(capacity), self._len)
            if target != self._cap:
                self._resize(target)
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
            new_buf = torch.empty(shape, dtype=src_buf.dtype, device=src_buf.device)
            if self._len > 0:
                new_buf.narrow(self._dim, 0, self._len).copy_(
                    src_buf.narrow(self._dim, 0, self._len)
                )
            setattr(self, name, new_buf)
        self._cap = target

    def set_length(self, length: int) -> None:
        '''Set the logical length to `length` (used in fixed-window mode to align the write pointer to a position).'''
        self._len = int(length)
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
        if self._mask_buf is None or self._mask_buf.shape[-1] != cap:
            self._mask_buf = torch.full(
                (1, 1, 1, cap), float('-inf'),
                dtype=self._k_buf.dtype, device=self._k_buf.device,
            )
        self._mask_buf.fill_(float('-inf'))
        if self._len > 0:
            self._mask_buf[..., :self._len] = 0.0
        return self._mask_buf

    @property
    def seq_length(self) -> int:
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

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor, dim: int = 2) -> Tuple[torch.Tensor, torch.Tensor]:
        n = k_new.shape[dim]
        if n == 0:
            return self.k, self.v

        if self._k_buf is None:
            self._dim = dim
            self._len = 0
            self._cap = 0
            cap = max(n, self.min_grow)
            k_shape = list(k_new.shape)
            k_shape[dim] = cap
            v_shape = list(v_new.shape)
            v_shape[dim] = cap
            self._k_buf = torch.empty(k_shape, dtype=k_new.dtype, device=k_new.device)
            self._v_buf = torch.empty(v_shape, dtype=v_new.dtype, device=v_new.device)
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
        self._sync_views()
        return self.k, self.v

    def reset(self):
        self.k = None
        self.v = None
        self._k_buf = None
        self._v_buf = None
        self._len = 0
        self._cap = 0
        self._mask_buf = None

    def to(self, device: torch.device = None, dtype: Optional[torch.dtype] = None) -> 'KVLayerCache':
        # Support dtype-only calls such as `cache.to(torch.float64)`
        if isinstance(device, torch.dtype):
            device, dtype = None, device
        if self._k_buf is not None:
            self._k_buf = self._k_buf.to(device=device, dtype=dtype)
            self._v_buf = self._v_buf.to(device=device, dtype=dtype)
            self._sync_views()
        return self


class TensorLayerCache(BasicLayerCache):
    '''Single-tensor cache. Suits MLA (kv_latent) and the optimised KEV (a single KV matrix)'''
    def __init__(self, concat_dim: int = 1):
        self.tensor: Optional[torch.Tensor] = None
        self.concat_dim = concat_dim
    
    @property
    def seq_length(self) -> int:
        if self.tensor is None:
            return 0
        return self.tensor.shape[self.concat_dim]
    
    def update(self, tensor_new: torch.Tensor) -> torch.Tensor:
        if self.tensor is None:
            self.tensor = tensor_new.detach()
        else:
            # detect a device mismatch and move automatically
            if self.tensor.device != tensor_new.device:
                self.to(tensor_new.device)
            self.tensor = torch.cat([self.tensor, tensor_new], dim=self.concat_dim)
        return self.tensor
    
    def reset(self):
        self.tensor = None

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'TensorLayerCache':
        if self.tensor is not None:
            self.tensor = self.tensor.to(device=device, dtype=dtype)
        return self


class FourierLayerCache(BasicLayerCache):
    '''Fourier Mixing specific cache (conv state + V cache + G cache)'''
    def __init__(self):
        self.conv_state: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.g_cache: Optional[torch.Tensor] = None

    @property
    def seq_length(self) -> int:
        return self.v_cache.shape[2] if self.v_cache is not None else 0

    def update(self, new_conv_state: torch.Tensor, v_new: torch.Tensor, g_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.conv_state = new_conv_state.detach()
        if self.v_cache is None:
            self.v_cache = v_new.detach()
            self.g_cache = g_new.detach()
        else:
            # detect a device mismatch and move automatically
            if self.v_cache.device != v_new.device:
                self.to(v_new.device)
            self.v_cache = torch.cat([self.v_cache, v_new], dim=2)
            self.g_cache = torch.cat([self.g_cache, g_new], dim=2)
        return self.conv_state, self.v_cache, self.g_cache

    def reset(self):
        self.conv_state = None
        self.v_cache = None
        self.g_cache = None

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'FourierLayerCache':
        if self.conv_state is not None:
            self.conv_state = self.conv_state.to(device=device, dtype=dtype)
        if self.v_cache is not None:
            self.v_cache = self.v_cache.to(device=device, dtype=dtype)
            self.g_cache = self.g_cache.to(device=device, dtype=dtype)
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
        self.quantized: Optional[torch.Tensor] = None
        self.min_val: Optional[torch.Tensor] = None
        self.scale: Optional[torch.Tensor] = None
        self.raw_tensor: Optional[torch.Tensor] = None
        self._seq_blocks = 0

    @property
    def seq_length(self) -> int:
        return self._seq_blocks

    def update_raw(self, tensor_new: torch.Tensor) -> torch.Tensor:
        if self.raw_tensor is None:
            self.raw_tensor = tensor_new.detach()
        else:
            if self.raw_tensor.device != tensor_new.device:
                self.to(tensor_new.device)
            self.raw_tensor = torch.cat([self.raw_tensor, tensor_new], dim=1)
        self._seq_blocks = self.raw_tensor.shape[1]
        return self.raw_tensor

    def update_fp4(self, quantized: torch.Tensor, min_val: torch.Tensor, scale: torch.Tensor, num_blocks: int):
        if self.quantized is None:
            self.quantized = quantized.detach()
            self.min_val = min_val.detach()
            self.scale = scale.detach()
            self._seq_blocks = num_blocks
        else:
            if self.quantized.device != quantized.device:
                self.to(quantized.device)
            # quantized: [B, num_blocks, D]
            # min_val & scale: [B, num_blocks, 1]
            self.quantized = torch.cat([self.quantized, quantized], dim=1)
            self.min_val = torch.cat([self.min_val, min_val], dim=1)
            self.scale = torch.cat([self.scale, scale], dim=1)
            self._seq_blocks += num_blocks
        return self.quantized, self.min_val, self.scale

    def reset(self):
        self.quantized = None
        self.min_val = None
        self.scale = None
        self.raw_tensor = None
        self._seq_blocks = 0

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'HCALayerCache':
        if self.quantized is not None:
            self.quantized = self.quantized.to(device=device)
            self.min_val = self.min_val.to(device=device, dtype=dtype)
            self.scale = self.scale.to(device=device, dtype=dtype)
        if self.raw_tensor is not None:
            self.raw_tensor = self.raw_tensor.to(device=device, dtype=dtype)
        return self

    
class CSALayerCache(BasicLayerCache):
    def __init__(self):
        self.kv_blocks: Optional[torch.Tensor] = None

    @property
    def seq_length(self) -> int:
        return self.kv_blocks.shape[1] if self.kv_blocks is not None else 0
    
    def update(self, new_kv_blocks: torch.Tensor) -> torch.Tensor:
        if self.kv_blocks is None:
            self.kv_blocks = new_kv_blocks.detach()
        else:
            if self.kv_blocks.device != new_kv_blocks.device:
                self.to(new_kv_blocks.device)
            self.kv_blocks = torch.cat([self.kv_blocks, new_kv_blocks], dim=1)
        return self.kv_blocks
    
    def reset(self):
        self.kv_blocks = None

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'CSALayerCache':
        if self.kv_blocks is not None:
            self.kv_blocks = self.kv_blocks.to(device=device, dtype=dtype)
        return self


class ModelCache:
    def __init__(self):
        self.layer_caches: Dict[int, BasicLayerCache] = {}
        self.device: Optional[torch.device] = None
    
    @property
    def seq_length(self) -> int:
        if len(self.layer_caches) > 0:
            first_cache = next(iter(self.layer_caches.values()))
            return first_cache.seq_length
        return 0

    def __len__(self) -> int:
        return len(self.layer_caches)
    
    def __getitem__(self, layer_idx: int) -> Optional[BasicLayerCache]:
        return self.layer_caches.get(layer_idx, None)
    
    def __setitem__(self, layer_idx: int, cache: BasicLayerCache):
        if self.device is not None:
            cache.to(self.device)
        self.layer_caches[layer_idx] = cache
    
    def reset(self):
        for c in self.layer_caches.values(): 
            c.reset()

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> 'ModelCache':
        self.device = device
        for k, v in self.layer_caches.items():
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
