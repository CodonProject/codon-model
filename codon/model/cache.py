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
    '''标准 MHA/GQA 的 KV 缓存 (K, V 独立存储)

    底层是「按需指数扩容」的预分配缓冲：每步 decode 只把新的 K/V 写进已有缓冲的
    尾部切片，而不是像 `torch.cat` 那样每步重新分配并搬运整段 K/V。

    `self.k` / `self.v` 始终是逻辑长度 `[..., :seq_length, ...]` 的视图，形状与旧的
    cat 版本完全一致，调用方（`MultiHeadAttention.forward` 等）无需改动。

    为什么值得改：decode 时每层每步都要更新 cache，`torch.cat` 的显存搬运量随序列
    长度线性增长，累计 O(L^2)；预分配 + 翻倍扩容的累计搬运量是 O(L)，并且省掉每步
    一次 cudaMalloc/free（本机一次 kernel launch 约 0.32 ms，分配同样不便宜）。

    扩容策略：需要更多容量时取 `max(2 * capacity, capacity + min_grow)`，与
    Python `list` 的摊还分析一致；`min_grow` 避免小 prefill 反复扩容。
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
        '''是否为固定窗口模式（`k`/`v` 返回整段容量视图）。'''
        return self._static

    def enable_static_window(self, capacity: Optional[int] = None) -> 'KVLayerCache':
        '''
        切到**固定形状 decode 窗口**模式，供 CUDA Graph 使用。

        普通模式下 `self.k/self.v` 是长度 `seq_length` 的视图，每步 decode 长度 +1，
        形状随之变化 → 无法 capture。固定窗口模式下：
        - `k`/`v` 始终返回整段容量 `[..., capacity, ...]` 的视图（形状不变）；
        - 无效位置由 `attention_mask()` 给出的加法掩码屏蔽；
        - 每次前向前用 `set_length(pos)` 把写指针设到目标位置（在 graph 外调用）。

        Args:
            capacity: 期望容量；给定时会先把缓冲扩到至少这么大。

        Returns:
            KVLayerCache: self。
        '''
        self._static = True
        if capacity is not None and self._k_buf is not None:
            target = max(int(capacity), self._len)
            if target != self._cap:
                self._resize(target)
        self._sync_views()
        return self

    def _resize(self, target: int) -> None:
        '''把缓冲重分配到恰好 `target` 个位置（保留已写入的前缀）。'''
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
        '''把逻辑长度设为 `length`（固定窗口模式下用于把写指针对齐到某个位置）。'''
        self._len = int(length)
        self._sync_views()

    def attention_mask(self) -> torch.Tensor:
        '''
        固定窗口模式下给 attention 的加法掩码 `[1, 1, 1, capacity]`：前 `seq_length`
        位为 0、其余为 `-inf`。

        掩码写入是 in-place 的（不重新分配），可以在 graph 外每步更新。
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
        '''当前预分配缓冲的序列长度容量（>= seq_length）。'''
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
                # 固定窗口不允许重新分配：形状一变 graph 就失效了。
                raise RuntimeError(
                    f'static KV window overflow: need {need} > capacity {self._cap}'
                )
            self._grow(need)

        # 缓存是推理用的：与旧实现一致，写入不携带梯度图。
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
        # 兼容 `cache.to(torch.float64)` 这种只给 dtype 的调用
        if isinstance(device, torch.dtype):
            device, dtype = None, device
        if self._k_buf is not None:
            self._k_buf = self._k_buf.to(device=device, dtype=dtype)
            self._v_buf = self._v_buf.to(device=device, dtype=dtype)
            self._sync_views()
        return self


class TensorLayerCache(BasicLayerCache):
    '''单张量缓存。适用于 MLA (kv_latent) 和优化后的 KEV (单个 KV 矩阵)'''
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
            # 自动检测设备不一致并进行转移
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
    '''Fourier Mixing 特有的缓存 (卷积状态 + V缓存 + G缓存)'''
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
            # 自动检测设备不一致并进行转移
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
    线性注意力 (Linear Attention / Mamba / Recurrent) 缓存。

    线性注意力的 Cache 是固定大小的状态矩阵，而非变长的 K/V concat：
        numerator  S_t = S_{t-1} + K_t^T * V_t          [Batch, Head, D_k, D_v]
        normalize  z_t = z_{t-1} + sum(K_t, dim=-1)     [Batch, Head, D_k]  （可选，用于 elu+1 核的归一化）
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
        累加线性注意力状态。

        Args:
            state_increment: numerator 增量 [B, H, Dk, Dv]。
            steps: 本步推进的 token 数（默认 1，供 seq_length 计数）。
            norm_increment: 归一化 z 增量 [B, H, Dk]；None 表示不使用归一化分母。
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
    GatedDeltaNet 的固定大小状态缓存。

    与 LinearAttentionLayerCache 不同：delta rule 是「先遗忘再写入」
    S = S·exp(g) + kᵀ(β(v − kᵀS))，不是加法累加，也无需归一化分母；
    另需三份 depthwise short conv 的历史缓存。
    '''
    def __init__(self, state=None, conv_state=None, seq_len=0):
        self.state = state          # [B, H, Dk, Dv] 带遗忘的 delta-rule 状态
        self.conv_state = conv_state  # (cq, ck, cv) 各 [B, D, conv_size-1]
        self._seq_len = seq_len

    @classmethod
    def from_payload(cls, payload, seq_len=0):
        '''从 prefill 的 payload 状态构建 cache，供后续 decode 使用。'''
        return cls(state=payload['state'], conv_state=payload['conv_state'], seq_len=seq_len)

    @property
    def seq_length(self) -> int:
        return self._seq_len

    def update(self, state, conv_state, steps=1):
        '''覆盖式写入：递归状态与 conv 历史整体替换，不累加。'''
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
    Kimi DeltaNet (KDA) 的固定大小状态缓存。

    状态布局与 GatedDeltaAttentionLayerCache 完全一致：
      - state: [B, H, Dk, Dv] 带遗忘的 delta-rule 状态；
      - conv_state: (cq, ck, cv) 三份 depthwise short conv 历史。

    KDA 与 GDN 的区别仅在衰减是「每通道对角」而非「每头标量」，状态本身同形，
    故直接继承其实现（from_payload / update / reset / to 全部沿用）。
    继承也保证 exp_loop._payload_to_cache 的 isinstance 分派能直接复用。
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
        else:
            if self.quantized.device != quantized.device:
                self.to(quantized.device)
            # quantized: [B, num_blocks, D]
            # min_val & scale: [B, num_blocks, 1]
            self.quantized = torch.cat([self.quantized, quantized], dim=1)
            self.min_val = torch.cat([self.min_val, min_val], dim=1)
            self.scale = torch.cat([self.scale, scale], dim=1)
        self._seq_blocks = self.quantized.shape[1]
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
    按 layer 的机制特征创建对应 KV 缓存。

    - MultiHeadFourier → FourierLayerCache
    - MultiHeadAttentionKEV → TensorLayerCache(concat_dim=2)
    - MLA（kv_lora_rank > 0）→ TensorLayerCache(concat_dim=1)
    - HCA（use_hca）→ HCALayerCache
    - CSA（use_csa）→ CSALayerCache
    - 标准 MHA / GQA（含纯 MultiHeadAttention 与 legacy 各模式）→ KVLayerCache
    - BasicLinearAttention → LinearAttentionLayerCache

    注意：为避免与 codon.block.attention 的模块级 import 环，本函数
    （而非模块顶层）延迟 import 具体注意力类型。
    '''
    if hasattr(layer, 'module'):
        layer = layer.module

    # 1) 属性路由（先）：MLA/HCA/CSA 特征可直接由属性判定
    if getattr(layer, 'use_hca', False):
        return HCALayerCache(fp4_storage=getattr(layer, 'hca_fp4_storage', True))
    if getattr(layer, 'use_csa', False):
        return CSALayerCache()
    if getattr(layer, 'kv_lora_rank', 0) > 0:
        return TensorLayerCache(concat_dim=1)

    # 2) 声明式路由：若 layer 覆写了 cache_type() 类方法（非契约默认值），优先采用。
    #    供 BasicAttention 系各机制声明自己的缓存类型（如线性注意力 → LinearAttentionLayerCache）。
    declared = getattr(type(layer), 'cache_type', None)
    if declared is not None:
        from codon.block.attention.base import BasicAttention as _BasicAttn
        declared_type = declared()
        if issubclass(type(layer), _BasicAttn) and declared_type is not BasicLayerCache:
            if declared_type is LinearAttentionLayerCache:
                return LinearAttentionLayerCache()
            return declared_type()

    # 3) 类型路由（后）：标准 MHA/GQA / KEV / Fourier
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
        # legacy 多机制实例：无 hca/csa/lora 特征时即标准 MHA/GQA 分支
        return KVLayerCache()

    raise TypeError(f'Unsupported layer type for cache creation: {type(layer).__name__}')