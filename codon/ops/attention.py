from codon import *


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


# torch >= 2.5 的 SDPA 原生支持 GQA（`enable_gqa`），省掉把 K/V 复制到 query 头数。
# 这里用一次极小张量的调用探测，而不是 inspect.signature（该 builtin 在部分平台没有签名）。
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


def _additive_causal_mask(tgt_len: int, src_len: int, dtype, device) -> torch.Tensor:
    '''右下对齐的加法因果掩码 [1, 1, tgt_len, src_len]，dtype 与 query 一致。'''
    causal = torch.tril(
        torch.ones((tgt_len, src_len), device=device, dtype=torch.bool),
        diagonal=src_len - tgt_len,
    ).view(1, 1, tgt_len, src_len)
    return torch.zeros((), dtype=dtype, device=device).masked_fill(~causal, float('-inf'))


def _expand_gqa_heads(key_states, value_states, num_q_heads: int):
    '''把 [B, Hk, L, D] 的 K/V 复制到 Hq 个头（每个 KV 头服务连续的 Hq/Hk 个 query 头）。'''
    group = num_q_heads // key_states.shape[1]
    if group <= 1:
        return key_states, value_states
    return (
        key_states.repeat_interleave(group, dim=1),
        value_states.repeat_interleave(group, dim=1),
    )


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

    性能要点（本机单次 kernel launch ≈ 320 us，所以「少发 kernel」比「少算」更重要）：

    1. **causal 不建掩码**：`attention_mask is None` 且 `tgt_len > 1` 时直接把
       `is_causal=True` 交给 SDPA，由 flash/mem-efficient 后端处理；旧实现无论
       如何都先 `torch.tril` 出一个 [L, L] 掩码（L=2048 时 16 MB + 2 次 launch），
       并且掩码存在会让后端无法选 flash kernel。
    2. **decode 不需要掩码**：`tgt_len == 1` 时单 query 可见全部 K，掩码是空操作。
    3. **GQA 默认复制 K/V**：`enable_gqa=True` 时直接把少头 K/V 交给 SDPA 的 GQA 路径，
       但它只在后端有融合 GQA 核时是净收益；没有时 SDPA 静默退回 math 路径（本机实测
       bf16 `[2,8,2048,96]`：expand + causal 1.13 ms / 58 MB vs enable_gqa 11.47 ms /
       683 MB）。所以 `MultiHeadAttention` 默认 `native_gqa=False`，先 expand 再进 SDPA。
    4. 掩码的 dtype 跟随 query（旧实现用 python float 构造，fp32 掩码 + bf16 输入时
       SDPA 会抛 RuntimeError，随后被吞掉落到手写路径，再在 matmul 处炸掉）。

    Args:
        query_states (torch.Tensor): [B, Hq, L, D]
        key_states (torch.Tensor): [B, Hk, S, D]（Hk 可小于 Hq，见 enable_gqa）
        value_states (torch.Tensor): [B, Hk, S, D]
        attention_mask (torch.Tensor, optional): 2D padding mask [B, S] 或加法掩码。
        output_attentions (bool, optional): 是否返回注意力权重（返回时必须走手写路径）。
        is_causal (bool, optional): 是否施加因果掩码。
        dropout (float, optional): dropout 概率。
        enable_gqa (bool, optional): K/V 头数少于 query 头数时，交给 SDPA 原生 GQA。
        additive_mask (bool, optional): 已知 `attention_mask` 是加法掩码时置 True，跳过
            「0/1 还是加法」的判别。该判别要在 host 上读 `mask.max()/min()`（D2H 同步），
            CUDA Graph capture 期间是非法的；固定窗口 decode 的掩码由 cache 生成，调用方
            直接声明它是加法掩码。

    Returns:
        AttentionOutput: Object containing attention output and optional weights.
    '''
    if attention_mask is not None and attention_mask.numel() == 0:
        attention_mask = None

    tgt_len = query_states.size(-2)
    src_len = key_states.size(-2)

    # 混合精度下 K/V 可能是 fp32（投影层 / cache），统一到 query dtype，避免后端拒绝
    if key_states.dtype != query_states.dtype:
        key_states = key_states.to(query_states.dtype)
    if value_states.dtype != query_states.dtype:
        value_states = value_states.to(query_states.dtype)

    # K/V 头数少于 query（GQA / MQA）且没有走原生 GQA 时，先复制到同头数：否则 SDPA
    # 会直接抛 RuntimeError 再落到手写路径（本机实测 math 路径慢 4-10 倍）。
    if not enable_gqa and key_states.shape[1] != query_states.shape[1]:
        key_states, value_states = _expand_gqa_heads(
            key_states, value_states, query_states.shape[1]
        )

    if attention_mask is not None:
        # [B, L]（Session / HF 风格的 padding mask：0 = padding）-> [B, 1, 1, L]，
        # 这样才能与 causal mask [1, 1, L, L] 广播。B == 1 时结果与原来的隐式广播一致，
        # B > 1 时原来会在 `attention_mask + causal_mask` 处直接报形状错。
        if attention_mask.dim() == 2:
            attention_mask = attention_mask.view(
                attention_mask.size(0), 1, 1, attention_mask.size(-1)
            )

        # Match query dtype rather than forcing FP32, so mixed-precision graphs
        # (e.g. FP16 ONNX exports) stay type-consistent end-to-end.
        if attention_mask.dtype != query_states.dtype:
            attention_mask = attention_mask.to(query_states.dtype)

        if not additive_mask and attention_mask.max() <= 1.0 and attention_mask.min() >= 0:
            # 0/1（含 bool）掩码：0 = 屏蔽 → -inf；加法掩码（含 -inf / 大负数）原样保留。
            neg_inf = torch.tensor(
                float('-inf'), dtype=attention_mask.dtype, device=attention_mask.device
            )
            zero = torch.tensor(
                0.0, dtype=attention_mask.dtype, device=attention_mask.device
            )
            attention_mask = torch.where(attention_mask == 0, neg_inf, zero)

    # ---- 快路径：能交给后端的就不自己构造掩码 ----
    # 目标是让 flash / mem-efficient 后端吃到 `is_causal=True`（无掩码、走融合核）。
    # 只有两种情况需要显式加法掩码：
    #   (a) 调用方给了掩码；
    #   (b) causal 且 `tgt_len != src_len`（带 cache 的 chunked prefill）——不同后端对
    #       q_len != kv_len 的对齐约定不完全一致，显式右下对齐最稳。
    if not output_attentions:
        needs_explicit_mask = attention_mask is not None or (
            bool(is_causal) and tgt_len > 1 and src_len != tgt_len
        )
        kwargs = {}
        if enable_gqa and _SUPPORTS_GQA_SDPA:
            kwargs['enable_gqa'] = True
        try:
            if needs_explicit_mask:
                attn_mask = attention_mask
                if is_causal and tgt_len > 1:
                    causal = _additive_causal_mask(
                        tgt_len, src_len, query_states.dtype, query_states.device
                    )
                    attn_mask = causal if attn_mask is None else attn_mask + causal
                output = F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=attn_mask,
                    is_causal=False,
                    dropout_p=dropout,
                    **kwargs,
                )
            else:
                # tgt_len == 1（decode）不需要掩码；纯 prefill 用 is_causal。
                use_causal_flag = bool(is_causal) and tgt_len > 1 and src_len == tgt_len
                output = F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=None,
                    is_causal=use_causal_flag,
                    dropout_p=dropout,
                    **kwargs,
                )
            return AttentionOutput(output=output, attention_weights=None)
        except (RuntimeError, TypeError):
            pass

    # ---- 手写路径：需要 attention weights，或后端拒绝了上面的调用 ----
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
