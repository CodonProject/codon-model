from typing import Optional, Tuple
import torch
import torch.nn as nn
from codon.block.norm import NativeRMSNorm
from codon.block.embedding import BasicEmbedding, RotaryEmbedding
from codon.ops import (
    AttentionOutput,
    apply_attention,
    is_exporting,
    validate_chunk_attention_params,
)
from codon.ops.qk_norm_rope import fused_qk_norm_rope, fused_qk_norm_rope_eligible
from codon.ops.attn_cuda import (
    triton_gqa_forward,
    triton_gqa_decode,
    HAS_TRITON_GQA,
    triton_attention_eligible,
    triton_gqa_shape_ok,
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
    and Triton GQA kernels for CUDA prefill and decode acceleration.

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
        window_size: Optional[int] = None,
        rope_dim: Optional[int] = 0,
        use_triton: bool = False,
        value_residual: Optional[str] = 'none',
        value_residual_lambda: float = 2.0,
        value_residual_init: float = 0.5,
        native_gqa: bool = False,
        qat: str = 'none',
        qat_bits: int = 8,
        fuse_qkv=False,
        chunk_size: Optional[int] = None,
        chunk_window_size: Optional[int] = None,
        sink_chunks: int = 0,
        backend: str = "auto",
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
            window_size (int, optional): Sliding-window size (maximum index
                                         distance). `None` = full attention;
                                         `0` = each query attends only to itself.
                                         With `is_causal=True`, query `i` attends
                                         to `j in [i - window_size, i]`
                                         (`window_size + 1` tokens including
                                         itself); otherwise `|i - j| <= window_size`.
                                         Supported by SDPA (additive window mask),
                                         the Triton GQA prefill kernel, and
                                         dynamic KV-cache trimming (keeps the last
                                         `window_size` past tokens + new chunk).
                                         Defaults to None.
            rope_dim (int, optional): If > 0, split the last `rope_dim` dims of each
                                      head and inject RoPE only there (partial rotary).
                                      Defaults to 0 (full-head RoPE via position_emb).
            use_triton (bool, optional): Enable Triton GQA kernels on CUDA prefill
                                         and decode (q_len == 1). The kernels are
                                         forward-only (inference /
                                         ``torch.no_grad()`` only); training,
                                         export and unsupported shapes fall back
                                         to the PyTorch path. Defaults to False.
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
            qat_bits (int, optional): weight bit width -- `8` (`Int8Linear`, W8A8, default)
                                  or `4` (`Int4Linear`, W4A8: 4-bit weights,
                                 activations still 8-bit). 4-bit requires `in_features`
                                 to be even for packing. Defaults to 8.
            fuse_qkv (bool | 'auto', optional): Replace the three q/k/v GEMMs with a single
                                 fused `[hidden, hidden + 2 * kv_dim]` projection
                                 (`qkv_proj`). One larger GEMM plus one split instead
                                 of three narrow GEMMs (better tensor-core occupancy,
                                 fewer kernel launches). Only valid for self-attention
                                 (`kv_states=None`) and incompatible with `qat=`.
                                 `'auto'` enables it only where it is a measured win
                                 (head_dim 128 or 256) and qat is off; it is still
                                 opt-in because it changes state-dict parameter names.
                                 Changes the state-dict parameter names
                                 (`q_proj/k_proj/v_proj` -> `qkv_proj`), so enable it
                                 for from-scratch runs, not for loading old
                                  checkpoints. Defaults to False.
            chunk_size (int, optional): Chunk-wise causal attention chunk length in
                                         tokens (block-causal when `is_causal=False`).
                                         `None` disables chunking. Strongly recommended
                                         for DiT / block-causal attention; chunk-aware
                                         caching and the Triton kernels support it too.
            chunk_window_size (int, optional): Chunk-level sliding window (maximum
                                         chunk distance). Requires `chunk_size`.
            sink_chunks (int, optional): Number of initial chunks every query can
                                         always attend to. Requires `chunk_size`.
                                         Defaults to 0.
        '''
        # The geometry (head_dim/kv_dim/num_kv_queries and the divisibility asserts) is derived by BasicAttention
        super().__init__(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
        )

        self.use_qk_norm = use_qk_norm
        self.use_gate = use_gate
        self.dropout = dropout
        self.is_causal = is_causal
        if window_size is not None and (
            not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 0
        ):
            raise ValueError(f'window_size must be a non-negative int or None, got {window_size!r}')
        self.window_size = window_size
        validate_chunk_attention_params(chunk_size, chunk_window_size, sink_chunks)
        self.chunk_size = chunk_size
        self.chunk_window_size = chunk_window_size
        self.sink_chunks = 0 if sink_chunks is None else sink_chunks
        self.rope_dim = rope_dim
        if backend not in ("auto", "torch", "sdpa", "triton"):
            raise ValueError(f"Unknown attention backend {backend!r}")
        if use_triton and backend in ("torch", "sdpa"):
            raise ValueError("use_triton conflicts with the selected backend")
        self.backend = backend
        self.use_triton = use_triton or backend == "triton"
        self.native_gqa = bool(native_gqa)
        if rope_dim < 0 or rope_dim >= self.head_dim:
            raise ValueError(
                f'rope_dim must satisfy 0 <= rope_dim < head_dim ({self.head_dim}), got {rope_dim}'
            )

        # 1. Query / Key / Value projections
        if isinstance(fuse_qkv, str) and fuse_qkv.lower() == 'auto':
            # Measured wins: single GEMM is 3-6% faster at head_dim 128/256; never
            # fuse under QAT (quantised projections are incompatible with qkv_proj).
            fuse_qkv = self.head_dim in (128, 256) and qat == 'none'
        self.fuse_qkv = bool(fuse_qkv)
        if self.fuse_qkv:
            # One fused GEMM instead of three narrow ones (operator fusion).
            self.qkv_proj = nn.Linear(
                hidden_size, hidden_size + 2 * self.kv_dim, bias=bias
            )
        else:
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)
            self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)

        # 2. QK normalization (per head)
        # With partial rotary only the non-rotary part (head_dim - rope_dim) is normalized;
        # the rotated slice is left untouched (same convention as the legacy MLA block).
        if use_qk_norm:
            norm_dim = self.head_dim - self.rope_dim if self.rope_dim > 0 else self.head_dim
            self.q_norm = NativeRMSNorm(norm_dim)
            self.k_norm = NativeRMSNorm(norm_dim)

        # 3. Optional output gate
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

        # 4. Output projection
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

        # 5. Value Residual(ResFormer,arXiv:2410.17897):V' = λ1·V_1 + λ2·V
        self.v_res = (ValueResidualGate(value_residual, init=value_residual_init,
                                        constant=value_residual_lambda)
                      if value_residual != 'none' else None)

        # 6. QAT: replace the selected projections with Int8Linear / Int4Linear (weights stay a bf16 master copy)
        self.qat = qat
        self.qat_bits = int(qat_bits)
        self.int8_projections = ()
        if qat != 'none':
            self.int8_projections = self._apply_qat(qat)

    def explain_backend(self, x, *, output_attentions=False, attention_mask=None):
        """Preflight the attention core before projection or cache updates."""
        if self.backend == "torch":
            return "torch: explicit attention"
        if output_attentions:
            return ("torch: attention weights requested" if self.backend == "auto"
                    else "unavailable: attention weights require torch")
        if not self.use_triton:
            return "sdpa: PyTorch selects the device kernel"
        reasons = []
        if not HAS_TRITON_GQA or not x.is_cuda:
            reasons.append("Triton GQA needs CUDA and Triton")
        if torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in self.parameters())):
            reasons.append("forward-only kernel")
        if attention_mask is not None or (self.training and self.dropout):
            reasons.append("mask or dropout")
        if not triton_gqa_shape_ok(self.head_dim, self.num_heads, self.num_kv_heads):
            reasons.append("head dimensions")
        if reasons:
            return ("unavailable: " if self.backend == "triton" else "sdpa: ") + ", ".join(reasons)
        return "triton: subject to projected dtype and cache layout"

    def _apply_qat(self, mode: str) -> Tuple[str, ...]:
        '''
        Replaces the projection layers with quantised linear layers according to the mode (in-place, idempotent).

        Args:
            mode (str): `'attn'` (all of q/k/v/o), `'qkv'` (q/k/v, o_proj kept),
                `'output'` (quantise o_proj only, zero perturbation to the softmax output distribution).

        Returns:
            tuple: names of the replaced attributes.
        '''
        from codon.qat import Int4Linear, Int8Linear

        if self.fuse_qkv:
            raise ValueError('fuse_qkv is incompatible with qat; disable one of them')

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
        '''Quantisation coverage; all zeros when `:attr:qat == 'none'`.'''
        from codon.qat import qat_summary

        return qat_summary(self)

    @classmethod
    def cache_type(cls) -> type:
        '''Standard MHA/GQA uses a KV cache.'''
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
            value_residual_state (ValueResidualState, optional): the cross-layer
                value carrier of ResFormer; None disables the mixing.

        Returns:
            AttentionOutput: Output tensor, optional weights, and updated cache.
        '''
        if (
            self.chunk_size is not None
            and kv_states is not None
            and kv_states is not hidden_states
        ):
            raise ValueError(
                'chunk_size chunk-wise causal attention is only supported for '
                'self-attention (kv_states must be None)'
            )

        if kv_states is None:
            kv_states = hidden_states

        if past_key_value is not None and not isinstance(past_key_value, KVLayerCache):
            raise TypeError(
                f'MultiHeadAttention requires KVLayerCache, '
                f'got {type(past_key_value).__name__}'
            )

        batch_size, q_len, _ = hidden_states.shape
        kv_len_input = kv_states.shape[1]

        if self.use_gate:
            G = torch.sigmoid(self.g_proj(hidden_states))

        # Under mixed-precision autocast the QK RMSNorm (an autocast fp32 op) promotes
        # Q/K back to fp32.  Determine the compute dtype up front so Q/K are restored
        # *before* RoPE: RoPE then runs in bf16/fp16 (halving its memory traffic and
        # letting the fused Triton RoPE kernel operate on half-precision tensors).
        try:
            device_type = hidden_states.device.type
            if torch.is_autocast_enabled(device_type):
                compute_dtype = torch.get_autocast_dtype(device_type)
            else:
                compute_dtype = None
        except Exception:
            compute_dtype = None

        # ---- 1. Query ----
        if self.fuse_qkv:
            if kv_states is not hidden_states:
                raise RuntimeError(
                    'fuse_qkv only supports self-attention (kv_states must be None)'
                )
            qkv = self.qkv_proj(hidden_states)
            q_t, k_t, v_t = qkv.split(
                (self.hidden_size, self.kv_dim, self.kv_dim), dim=-1
            )
            q = self.reshape_q(q_t, q_len, batch_size)
        else:
            q = self.reshape_q(self.q_proj(hidden_states), q_len, batch_size)

        # For full-head RoPE the per-head RMSNorm and rotation can run as one
        # fused kernel. Prepare the RoPE tables once and share them between q and k.
        qk_rope_tables = None
        if (
            self.use_qk_norm
            and self.rope_dim == 0
            and position_emb is not None
            and isinstance(position_emb, RotaryEmbedding)
            and not is_exporting()
        ):
            q_weight = getattr(self.q_norm, 'weight', None)
            k_weight = getattr(self.k_norm, 'weight', None)
            if q_weight is not None and k_weight is not None:
                try:
                    cos, sin = position_emb.cos_sin(
                        q, positions=embedding_pos, start_pos=embedding_start
                    )
                except (AttributeError, TypeError):
                    qk_rope_tables = None
                else:
                    if (
                        cos.shape[-1] == self.head_dim
                        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                        and k_weight.shape[0] == self.head_dim
                    ):
                        qk_rope_tables = (cos, sin, q_weight, k_weight)

        if self.rope_dim > 0:
            # Partial rotary: normalize the non-rotary part, rotate the last rope_dim
            q_c, q_p = q.split([self.head_dim - self.rope_dim, self.rope_dim], dim=-1)
            if self.use_qk_norm:
                q_c = self.q_norm(q_c)
            if compute_dtype in (torch.float16, torch.bfloat16) and q_c.dtype == torch.float32:
                q_c = q_c.to(compute_dtype)
            if position_emb is not None:
                q_p = position_emb(q_p, start_pos=embedding_start, positions=embedding_pos)
            q = torch.cat([q_c, q_p], dim=-1)
        else:
            fused_q = None
            if qk_rope_tables is not None:
                cos, sin, q_weight, _ = qk_rope_tables
                if (
                    (compute_dtype is None or q.dtype == compute_dtype)
                    and fused_qk_norm_rope_eligible(q, q_weight, cos, sin)
                ):
                    eps = self.q_norm.eps if getattr(self.q_norm, 'eps', None) is not None else (
                        torch.finfo(torch.float32).eps
                        if compute_dtype in (torch.float16, torch.bfloat16)
                        else torch.finfo(q.dtype).eps
                    )
                    fused_q = fused_qk_norm_rope(q, q_weight, eps, cos, sin)
            if fused_q is not None:
                q = fused_q
            else:
                if self.use_qk_norm:
                    q = self.q_norm(q)
                if compute_dtype in (torch.float16, torch.bfloat16) and q.dtype == torch.float32:
                    q = q.to(compute_dtype)
                if position_emb is not None:
                    q = position_emb(q, start_pos=embedding_start, positions=embedding_pos)

        # Triton kernel eligibility (forward-only, inference only, fp16/bf16/fp32,
        # power-of-two head_dim, export/meta guarded). q_len == 1 uses the decode
        # kernel, q_len > 1 the tiled prefill kernel. See attn_cuda._dispatch.
        triton_eligible = (
            triton_attention_eligible(
                q,
                use_triton=self.use_triton,
                output_attentions=output_attentions,
                dropout=self.dropout if self.training else 0.0,
                allow_single_query=True,
            )
            and triton_gqa_shape_ok(self.head_dim, self.num_heads, self.num_kv_heads)
        )

        # ---- 2. Key / Value (standard MHA / GQA) ----
        use_cache = past_key_value is not None
        # With a fixed-window decode the mask comes from the cache and is already additive (no 0/1 detection needed).
        additive_mask = False
        if self.fuse_qkv:
            k = self.reshape_kv(k_t, kv_len_input, batch_size)
            v = self.reshape_kv(v_t, kv_len_input, batch_size)
        else:
            k = self.reshape_kv(self.k_proj(kv_states), kv_len_input, batch_size)
            v = self.reshape_kv(self.v_proj(kv_states), kv_len_input, batch_size)
        if self.v_res is not None:
            v = self.v_res(v, value_residual_state)

        current_key_value = None
        if self.rope_dim > 0:
            k_c, k_p = k.split([self.head_dim - self.rope_dim, self.rope_dim], dim=-1)
            if self.use_qk_norm:
                k_c = self.k_norm(k_c)
            if compute_dtype in (torch.float16, torch.bfloat16) and k_c.dtype == torch.float32:
                k_c = k_c.to(compute_dtype)
            if position_emb is not None:
                k_p = position_emb(k_p, start_pos=embedding_start, positions=embedding_pos)
            k = torch.cat([k_c, k_p], dim=-1)
        else:
            fused_k = None
            if qk_rope_tables is not None:
                cos, sin, _, k_weight = qk_rope_tables
                if (
                    (compute_dtype is None or k.dtype == compute_dtype)
                    and fused_qk_norm_rope_eligible(k, k_weight, cos, sin)
                ):
                    eps = self.k_norm.eps if getattr(self.k_norm, 'eps', None) is not None else (
                        torch.finfo(torch.float32).eps
                        if compute_dtype in (torch.float16, torch.bfloat16)
                        else torch.finfo(k.dtype).eps
                    )
                    fused_k = fused_qk_norm_rope(k, k_weight, eps, cos, sin)
            if fused_k is not None:
                k = fused_k
            else:
                if self.use_qk_norm:
                    k = self.k_norm(k)
                if compute_dtype in (torch.float16, torch.bfloat16) and k.dtype == torch.float32:
                    k = k.to(compute_dtype)
                if position_emb is not None:
                    k = position_emb(k, start_pos=embedding_start, positions=embedding_pos)

        # Safety net: if any branch above still produced fp32 Q/K/V (e.g. QK norm
        # without autocast compute dtype), restore the half-precision compute dtype
        # before attention sees the tensors.
        if compute_dtype in (torch.float16, torch.bfloat16):
            if q.dtype == torch.float32:
                q = q.to(compute_dtype)
            if k.dtype == torch.float32:
                k = k.to(compute_dtype)
            if v.dtype == torch.float32:
                v = v.to(compute_dtype)

        if use_cache:
            k, v = past_key_value.update(
                k, v, dim=2,
                window_size=self.window_size,
                chunk_size=self.chunk_size,
                chunk_window_size=self.chunk_window_size,
                sink_chunks=self.sink_chunks,
            )
            current_key_value = past_key_value
            if attention_mask is None and past_key_value.is_static:
                # Fixed-window decode: k/v covers the whole capacity (static shape) and invalid positions are masked by the additive mask,
                # so the whole decode path can go into a CUDA Graph.
                attention_mask = past_key_value.attention_mask()
                additive_mask = True

        # Audio-only short-query specialization; other users retain the normal dispatch.
        audio_attention = getattr(self, "audio_attention", None)
        short_out = None
        if (self.backend == "auto" and audio_attention is not None and use_cache and attention_mask is None
                and self.is_causal and not output_attentions and self.chunk_size is None
                and not self.training and not self.use_triton):
            short_out = audio_attention(q, k, v, self.window_size)
        if short_out is not None:
            out = short_out.transpose(1, 2).contiguous().view(batch_size, q_len, self.hidden_size)
            out = self.o_proj(out)
            if self.use_gate:
                out = out * G
            return AttentionOutput(output=out, past_key_value=current_key_value)

        # Triton GQA Prefill / Decode
        if (triton_eligible and HAS_TRITON_GQA and attention_mask is None
                and not (torch.is_grad_enabled() and (k.requires_grad or v.requires_grad))):
            if q_len == 1:
                out = triton_gqa_decode(
                    q, k, v,
                    is_causal=self.is_causal,
                    window_size=self.window_size,
                    chunk_size=self.chunk_size,
                    chunk_window_size=self.chunk_window_size,
                    sink_chunks=self.sink_chunks,
                )
            else:
                out = triton_gqa_forward(
                    q, k, v,
                    is_causal=self.is_causal,
                    window_size=self.window_size,
                    chunk_size=self.chunk_size,
                    chunk_window_size=self.chunk_window_size,
                    sink_chunks=self.sink_chunks,
                )
            out = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.hidden_size)
            out = self.o_proj(out)
            if self.use_gate:
                out = out * G
            return AttentionOutput(output=out, past_key_value=current_key_value)

        if self.backend == "triton":
            raise RuntimeError("Triton GQA requires compatible CUDA inference inputs without an explicit mask")

        # ---- 3. GQA heads ----
        # By default K/V is explicitly copied to the query head count so SDPA can use the mem-efficient / flash fused kernels.
        # Measured (RTX 5070 Laptop, torch 2.13, bf16, [2,8,2048,96]): expand + is_causal 1.13 ms /
        # 58 MB, whereas enable_gqa=True takes 11.47 ms /
        # 683 MB because the backend has no fused GQA kernel and silently falls back to the math path. So "native GQA" is only worth enabling once the backend is known to support it (native_gqa=True).
        native_gqa = self.native_gqa and self.num_kv_queries > 1 and not output_attentions
        if self.num_kv_queries > 1 and not native_gqa:
            kv_seq_len_total = k.shape[2]
            k = k[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_queries, kv_seq_len_total, self.head_dim)
            v = v[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_queries, kv_seq_len_total, self.head_dim)
            k = k.reshape(batch_size, self.num_heads, kv_seq_len_total, self.head_dim)
            v = v.reshape(batch_size, self.num_heads, kv_seq_len_total, self.head_dim)

        # ---- 4. Scaled dot-product attention ----
        # CPU BF16 SDPA can round differently for a single query and a prefill.
        # Keep QAT projections quantized, accumulating attention in float32.
        attn_dtype = q.dtype
        if self.qat != "none" and q.device.type == "cpu" and q.dtype == torch.bfloat16:
            q, k, v = q.float(), k.float(), v.float()
        attn_output = apply_attention(
            q, k, v,
            backend=self.backend,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            is_causal=self.is_causal,
            dropout=self.dropout if self.training else 0.0,
            enable_gqa=native_gqa,
            additive_mask=additive_mask,
            window_size=self.window_size,
            chunk_size=self.chunk_size,
            chunk_window_size=self.chunk_window_size,
            sink_chunks=self.sink_chunks,
            # Only the static KV window exposes the whole capacity buffer with the
            # logical positions at its start; dynamic caches end at the current token,
            # so the default right-bottom alignment already matches the queries.
            window_q_end=(
                current_key_value.seq_length
                if current_key_value is not None and current_key_value.is_static
                else None
            ),
        )

        output = attn_output.output.to(attn_dtype)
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
