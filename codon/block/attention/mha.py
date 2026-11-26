from codon import *
from codon.block.embedding import BasicEmbedding
from codon.ops import (
    AttentionOutput,
    apply_attention
)
from codon.ops.attn_cuda import (
    triton_gqa_forward,
    HAS_TRITON_GQA
)
from codon.model.cache import (
    BasicLayerCache,
    KVLayerCache
)
from codon.block.attention.base import BasicAttention
from codon.block.value_residual import ValueResidualGate


class MultiHeadAttention(BasicAttention):
    '''
    Pure Multi-Head Attention (MHA / GQA) module.

    Supports standard MHA, Grouped Query Attention (GQA), QK Normalization,
    an optional output gate, RoPE injection via an external position embedding,
    and Triton GQA kernels for CUDA Prefill acceleration.

    This is the mechanism-split successor of the original `MultiHeadAttention`
    (now `MultiHeadAttentionLegacy`), which bundled MHA/MLA/HCA/CSA in one class.

    Attributes:
        q_proj (nn.Linear): Query projection.
        k_proj (nn.Linear): Key projection (GQA-compressed).
        v_proj (nn.Linear): Value projection (GQA-compressed).
        o_proj (nn.Linear): Output projection.
        q_norm (nn.RMSNorm, optional): Per-head Q normalization.
        k_norm (nn.RMSNorm, optional): Per-head K normalization.
        g_proj (nn.Linear, optional): Output gating projection.
    '''
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        use_qk_norm: Optional[bool] = True,
        use_gate: Optional[bool] = False,
        dropout: Optional[float] = 0.1,
        bias: Optional[bool] = True,
        is_causal: Optional[bool] = True,
        rope_dim: Optional[int] = 0,
        use_triton: bool = False,
        value_residual: Optional[str] = 'none',
        value_residual_lambda: float = 2.0,
        value_residual_init: float = 0.5,
        native_gqa: bool = False,
        qat: str = 'none',
        qat_bits: int = 8,
    ):
        '''
        Initialize a standard MHA / GQA attention layer.

        Args:
            hidden_size (int): Hidden dimension.
            num_heads (int): Number of attention heads.
            num_kv_heads (int, optional): Number of KV heads for GQA.
                                          If None, defaults to num_heads (MHA).
            use_qk_norm (bool, optional): Apply per-head RMSNorm to Q and K.
                                          Defaults to True.
            use_gate (bool, optional): Apply a sigmoid gate on the output.
                                       Defaults to False.
            dropout (float, optional): Attention dropout probability. Defaults to 0.1.
            bias (bool, optional): Whether the linear projections have bias.
                                   Defaults to True.
            is_causal (bool, optional): Whether to apply a causal mask.
                                        Defaults to True (decoder).
            rope_dim (int, optional): If > 0, split the last `rope_dim` dims of each
                                      head and inject RoPE only there (partial rotary).
                                      Defaults to 0 (full-head RoPE via position_emb).
            use_triton (bool, optional): Enable Triton GQA kernels on CUDA prefill.
                                         Defaults to False.
            value_residual (str, optional): Value Residual (ResFormer) mode in
                                            'none' / 'identity' / 'constant' /
                                            'learnable'. Defaults to 'none'.
            value_residual_lambda (float, optional): λ for the 'constant' mode.
                                                     Defaults to 2.0.
            value_residual_init (float, optional): initial λ1 / λ2 for the
                                                   'learnable' mode. Defaults to 0.5.
            native_gqa (bool, optional): Pass K/V with fewer heads straight to
                                         SDPA's `enable_gqa` path instead of copying
                                         them to the query head count. Only a win
                                         when the backend has a fused GQA kernel;
                                         otherwise SDPA silently falls back to the
                                         math path (measured 10x slower here).
                                         Defaults to False.
            qat (str, optional): QAT mode for the projections —
                                 `'none'` / `'attn'` (q,k,v,o) / `'qkv'`
                                 (q,k,v) / `'output'` (o only). Weights stay bf16
                                 masters; only the forward GEMM runs quantized.
                                 QK-norm, RoPE, the sigmoid gate and the KV cache
                                 stay high precision. Note that the quantized
                                 linear layer falls back to bf16 for narrow layers
                                 (`out_features < 256`, e.g. the k/v
                                 projections of a GQA layer) because there the
                                 quantization cost exceeds the GEMM gain —
                                 pass `force_int8` on those layers explicitly if
                                 you want them quantized anyway.
                                 Defaults to `'none'`.
            qat_bits (int, optional): 权重位宽 — `8`（`Int8Linear`，W8A8，默认）
                                 或 `4`（`Int4Linear`，W4A8：权重 4-bit、
                                 激活仍 8-bit）。4-bit 需要 `in_features`
                                 为偶数才能打包。Defaults to 8.
        '''
        # 几何推导（head_dim/kv_dim/num_kv_queries 及整除断言）由 BasicAttention 完成
        super().__init__(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
        )

        self.use_qk_norm = use_qk_norm
        self.use_gate = use_gate
        self.dropout = dropout
        self.is_causal = is_causal
        self.rope_dim = rope_dim
        self.use_triton = use_triton
        self.native_gqa = bool(native_gqa)

        # 1. Query / Key / Value projections
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)

        # 2. QK normalization (per head)
        if use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)

        # 3. Optional output gate
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

        # 4. Output projection
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

        # 5. Value Residual（ResFormer，arXiv:2410.17897）：V' = λ1·V_1 + λ2·V
        self.v_res = (ValueResidualGate(value_residual, init=value_residual_init,
                                        constant=value_residual_lambda)
                      if value_residual != 'none' else None)

        # 6. QAT：把选中的投影换成 Int8Linear / Int4Linear（权重仍是 bf16 master）
        self.qat = qat
        self.qat_bits = int(qat_bits)
        self.int8_projections = ()
        if qat != 'none':
            self.int8_projections = self._apply_qat(qat)

    def _apply_qat(self, mode: str) -> Tuple[str, ...]:
        '''
        按模式把投影层替换成量化线性层（in-place，幂等）。

        Args:
            mode (str): `'attn'`（q/k/v/o 全部）、`'qkv'`（q/k/v，保留 o_proj）、
                `'output'`（只量化 o_proj，对 softmax 输出分布零扰动）。

        Returns:
            tuple: 被替换的属性名。
        '''
        from codon.qat import Int4Linear, Int8Linear

        cls = Int4Linear if self.qat_bits == 4 else Int8Linear
        modes = {
            'attn': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
            'qkv': ('q_proj', 'k_proj', 'v_proj'),
            'output': ('o_proj',),
        }
        if mode not in modes:
            raise ValueError(
                f"unknown qat mode {mode!r}; expected one of {sorted(modes)}"
            )
        names = modes[mode]
        for name in names:
            layer = getattr(self, name)
            if not isinstance(layer, (Int8Linear, Int4Linear)):
                setattr(self, name, cls.from_linear(layer))
        return tuple(names)

    def qat_summary(self) -> dict:
        '''量化覆盖情况；`:attr:qat == 'none'` 时为全零。'''
        from codon.qat import qat_summary

        return qat_summary(self)

    @classmethod
    def cache_type(cls) -> type:
        '''标准 MHA/GQA 使用 KV 缓存。'''
        return KVLayerCache

    def forward(
        self,
        hidden_states: torch.Tensor,
        kv_states: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: BasicEmbedding = None,
        embedding_start: int = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[BasicLayerCache] = None,
        value_residual_state=None,
    ) -> AttentionOutput:
        '''
        Standard MHA / GQA forward pass with optional KV cache and RoPE.

        Args:
            hidden_states (torch.Tensor): Input hidden states [B, L, H].
            kv_states (torch.Tensor, optional): Key/value source states.
                                                If None, uses hidden_states.
            attention_mask (torch.Tensor, optional): Attention mask.
            output_attentions (bool, optional): Return attention weights.
            position_emb (BasicEmbedding, optional): Positional embedding module.
            embedding_start (int, optional): Starting position index.
            embedding_pos (torch.Tensor, optional): Explicit position indices.
            past_key_value (BasicLayerCache, optional): KV cache (KVLayerCache).
            value_residual_state (ValueResidualState, optional): ResFormer 的跨层
                value 载体；None 时不做混合。

        Returns:
            AttentionOutput: Output tensor, optional weights, and updated cache.
        '''
        if kv_states is None:
            kv_states = hidden_states

        batch_size, q_len, _ = hidden_states.shape
        kv_len_input = kv_states.shape[1]

        if self.use_gate:
            G = torch.sigmoid(self.g_proj(hidden_states))

        # Triton kernel eligibility: CUDA prefill (q_len > 1), no attn-weights request
        can_use_triton = self.use_triton and hidden_states.is_cuda and q_len > 1 and not output_attentions

        # ---- 1. Query ----
        q = self.reshape_q(self.q_proj(hidden_states), q_len, batch_size)

        if self.rope_dim > 0:
            # Partial rotary: normalize the non-rotary part, rotate the last rope_dim
            q_c, q_p = q.split([self.head_dim - self.rope_dim, self.rope_dim], dim=-1)
            if self.use_qk_norm:
                q_c = self.q_norm(q_c)
            if position_emb is not None:
                q_p = position_emb(q_p, start_pos=embedding_start, positions=embedding_pos)
            q = torch.cat([q_c, q_p], dim=-1)
        else:
            if self.use_qk_norm:
                q = self.q_norm(q)
            if position_emb is not None:
                q = position_emb(q, start_pos=embedding_start, positions=embedding_pos)

        # ---- 2. Key / Value (standard MHA / GQA) ----
        use_cache = isinstance(past_key_value, KVLayerCache)
        # 固定窗口 decode 时掩码由 cache 给出，本身已是加法掩码（无需再判别 0/1）。
        additive_mask = False
        k = self.reshape_kv(self.k_proj(kv_states), kv_len_input, batch_size)
        v = self.reshape_kv(self.v_proj(kv_states), kv_len_input, batch_size)
        if self.v_res is not None:
            v = self.v_res(v, value_residual_state)

        current_key_value = None
        if self.rope_dim > 0:
            k_c, k_p = k.split([self.head_dim - self.rope_dim, self.rope_dim], dim=-1)
            if self.use_qk_norm:
                k_c = self.k_norm(k_c)
            if position_emb is not None:
                k_p = position_emb(k_p, start_pos=embedding_start, positions=embedding_pos)
            k = torch.cat([k_c, k_p], dim=-1)
        else:
            if self.use_qk_norm:
                k = self.k_norm(k)
            if position_emb is not None:
                k = position_emb(k, start_pos=embedding_start, positions=embedding_pos)

        if use_cache:
            k, v = past_key_value.update(k, v, dim=2)
            current_key_value = past_key_value
            if attention_mask is None and past_key_value.is_static:
                # 固定窗口 decode：k/v 是整段容量（形状静态），无效位置靠加法掩码屏蔽，
                # 这样整条 decode 路径可以进 CUDA Graph。
                attention_mask = past_key_value.attention_mask()
                additive_mask = True

        # Triton GQA Prefill
        if can_use_triton and HAS_TRITON_GQA and attention_mask is None:
            try:
                out = triton_gqa_forward(q, k, v)
                out = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.hidden_size)
                out = self.o_proj(out)
                if self.use_gate:
                    out = out * G
                return AttentionOutput(output=out, past_key_value=current_key_value)
            except Exception:
                pass

        # ---- 3. GQA heads ----
        # 默认显式把 K/V 复制到 query 头数：这样 SDPA 能用 mem-efficient / flash 融合核。
        # 实测（RTX 5070 Laptop, torch 2.13, bf16, [2,8,2048,96]）：expand + is_causal 1.13 ms /
        # 58 MB，而 enable_gqa=True 因为后端没有 GQA 融合核、静默退回 math 路径要 11.47 ms /
        # 683 MB。所以「原生 GQA」只在确认后端支持时才值得开（native_gqa=True）。
        native_gqa = self.native_gqa and self.num_kv_queries > 1 and not output_attentions
        if self.num_kv_queries > 1 and not native_gqa:
            kv_seq_len_total = k.shape[2]
            k = k[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_queries, kv_seq_len_total, self.head_dim)
            v = v[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_queries, kv_seq_len_total, self.head_dim)
            k = k.reshape(batch_size, self.num_heads, kv_seq_len_total, self.head_dim)
            v = v.reshape(batch_size, self.num_heads, kv_seq_len_total, self.head_dim)

        # ---- 4. Scaled dot-product attention ----
        attn_output = apply_attention(
            q, k, v,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            is_causal=self.is_causal,
            dropout=self.dropout if self.training else 0.0,
            enable_gqa=native_gqa,
            additive_mask=additive_mask,
        )

        output = attn_output.output
        attention_weights = attn_output.attention_weights
        output = output.transpose(1, 2).contiguous().view(batch_size, q_len, self.hidden_size)
        output = self.o_proj(output)

        if self.use_gate:
            output = output * G

        return AttentionOutput(
            output=output,
            attention_weights=attention_weights,
            past_key_value=current_key_value
        )
