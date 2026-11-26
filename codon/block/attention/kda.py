from codon import *
from codon.block.attention.base import BasicLinearAttention
from codon.block.attention.gdn import GatedRMSNorm
from codon.block.value_residual import ValueResidualGate
from codon.model.cache import KimiDeltaAttentionLayerCache
from codon.ops import AttentionOutput
from codon.ops.attn_cuda.kda import (
    recurrent_kimi_delta_rule,
    chunk_kimi_delta_rule,
)


class KimiDeltaAttention(BasicLinearAttention):
    '''
    Kimi Delta Attention (KDA) 注意力（Kimi Linear，arXiv:2510.26692）。

    在 Gated DeltaNet 的 delta rule 上，把「每头标量遗忘门」换成「每通道对角遗忘门」：

        S_t = (I - β_t k_t k_tᵀ) Diag(α_t) S_{t-1} + β_t k_t v_tᵀ
        o_t = q_tᵀ S_t

    其中 α_t ∈ R^{d_k} 由低秩投影（f_proj）给出，逐通道不同；GDN 等价于
    α_t = α_t·1 的标量特例。骨架与 `GatedDeltaAttention` 一致：q/k L2 归一化、
    depthwise short conv、δ-rule 递归状态、输出 RMSNorm + 输出门，故 cache 契约
    与 payload 完全兼容（只是输出门激活为 sigmoid，见 fla 的 FusedRMSNormGated）。

    几何与 BasicLinearAttention 不同：key/query 头维 dk（默认 = head_dim），
    value 头维 dv = dk * expand_v（被放大），故绕过父类 reshape_q/reshape_kv，
    forward 全量重写，仅继承类型身份与 hidden_size/num_heads/head_dim 字段。
    '''
    def __init__(self, hidden_size, num_heads, head_k_dim=None, expand_v=1.0,
                 conv_size=4, chunk_size=None, bias=False, dropout=0.0,
                 gate_rank=None, allow_neg_eigval=False,
                 value_residual='none', value_residual_lambda=2.0,
                 value_residual_init=0.5, compile_forward=False,
                 compile_mode='reduce-overhead', compile_op=False,
                 compile_op_mode='default', compile_train=False,
                 compile_train_mode='default', **kwargs):
        '''
        Args:
            head_k_dim: key/query 头维 dk；None 时取 hidden_size // num_heads。
            expand_v: value 头维放大倍数，dv = dk * expand_v（KDA 论文默认 1.0）。
            conv_size: depthwise short conv 的核宽（默认 4）。
            chunk_size: chunk-wise 并行的块长；None（默认）按序列长度自动选
                （≤768 用 64、≥3072 用 256、其余 128）。块内核按 2 的幂二分成
                batched matmul，实测 auto 档在 L=512/2048/4096 分别约
                2.7 / 4.8 / 10.3 ms（B=1,H=8,D=128，fp32）。
            gate_rank: f_proj / g_proj 低秩中间维；None 时取 dv（论文取值）。
            allow_neg_eigval: 若为 True，β = 2·sigmoid(·) ∈ (0, 2)，
                对应 delta rule 矩阵 (I - β k kᵀ) 允许负特征值（Kimi Linear 的选项）。
            compile_forward: 推理时用 torch.compile 包整层前向（默认 False）。
                整层 fused 主要是消掉 conv / silu / normalize / gating 的一串
                kernel launch；本机 L=2048 实测 7.25 → 4.12 ms（reduce-overhead）。
                只在 eval() 且 past_key_value is None 时生效（带 KV cache 的
                decode 走 eager，配合 codon.exp.DecodeGraph 更快）。每个新
                输入形状都会触发一次编译（数秒），首次调用后走缓存。
            compile_mode: 传给 torch.compile 的 mode，默认 'reduce-overhead'
                （CUDA Graphs，launch 受限时最优）；'default' 首次编译更慢但
                不占 graph pool。
            compile_op: 用 torch.compile 包块内核 `chunk_kimi_delta_rule`
                （前向 + 反向，训练也可用）。块内核一次 fwd+bwd 要发上千个
                kernel，属于 dispatch 受限：本机 L=512 实测 10.1 → 3.3 ms、
                L=1024 11.6 → 4.5 ms（bf16，B=1,H=8,D=128，含反向）。
                与 compile_forward 的区别：那个编译整层、只在推理生效；
                这个只编译算子、训练时同样生效，编译单元小得多。两者不必
                同时开；若外层已经 torch.compile 整个模型，本项收益会被覆盖。
                每个新输入形状（序列长度变化）都会单独编译一次。
            compile_op_mode: 传给算子 torch.compile 的 mode，默认 'default'
                （autograd 下不能用 CUDA Graphs 的 'reduce-overhead'）。
            compile_train: 训练态也用 torch.compile 包整层前向（含反向）。
                只编译算子（`compile_op`）拿不到 conv/norm/gating 的融合，
                整层编译在训练 fwd+bwd 上实测 L=512 15.4 → 5.3 ms、L=2048
                35.9 → 14.0 ms（约 2.6–2.9×，比 `compile_op` 的 2.1× 更划算）。
                只在 `training` 且 `past_key_value is None` 时生效；与 `compile_op`
                同时开启时整层编译优先（算子编译会被 inline）。
            compile_train_mode: 训练态整层编译的 mode，默认 'default'
                （'reduce-overhead' 会启用 CUDA Graphs，autograd 下不安全）。
        '''
        super().__init__(hidden_size=hidden_size, num_heads=num_heads,
                         num_kv_heads=num_heads, dropout=dropout, bias=bias, **kwargs)

        self.dk = head_k_dim or self.head_dim
        self.dv = int(self.dk * expand_v)
        self.conv_size = conv_size
        self.chunk_size = chunk_size
        self.allow_neg_eigval = allow_neg_eigval
        dk_all = self.num_heads * self.dk
        dv_all = self.num_heads * self.dv
        rank = gate_rank or self.dv

        # 覆盖父类按 head_dim/kv_dim 建的投影（几何不符）
        self.q_proj = nn.Linear(hidden_size, dk_all, bias=bias)
        self.k_proj = nn.Linear(hidden_size, dk_all, bias=bias)
        self.v_proj = nn.Linear(hidden_size, dv_all, bias=bias)
        # 遗忘门：低秩投影到「每通道」log 增量 —— KDA 相对 GDN 的关键差异
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, rank, bias=False),
            nn.Linear(rank, dk_all, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=bias)   # 写入强度 β
        # 输出门：同样低秩中间维（论文用 dv）
        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, rank, bias=False),
            nn.Linear(rank, dv_all, bias=True),
        )
        self.o_proj = nn.Linear(dv_all, hidden_size, bias=bias)           # 输入是 dv_all

        # depthwise short conv（padding 手动处理以支持缓存）
        self.q_conv = nn.Conv1d(dk_all, dk_all, conv_size, groups=dk_all, bias=False)
        self.k_conv = nn.Conv1d(dk_all, dk_all, conv_size, groups=dk_all, bias=False)
        self.v_conv = nn.Conv1d(dv_all, dv_all, conv_size, groups=dv_all, bias=False)

        # Mamba2 风格参数化：α = exp(-A * softplus(f + dt_bias))，A 每头标量、dt_bias 逐通道
        A = torch.empty(self.num_heads).uniform_(1, 16)
        self.A_log = nn.Parameter(A.log())
        dt = torch.exp(torch.rand(dk_all) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        self.compile_forward = bool(compile_forward)
        self.compile_mode = compile_mode
        self._compiled_forward = None
        self._compiled_key = None                          # 'eval' / 'train'
        self._compiled_used_mode = None
        self.compile_op = bool(compile_op)
        self.compile_op_mode = compile_op_mode
        self._compiled_chunk = None
        self.compile_train = bool(compile_train)
        self.compile_train_mode = compile_train_mode

        self.o_norm = GatedRMSNorm(self.dv, activation='sigmoid')

        # Value Residual（ResFormer，arXiv:2410.17897）：V' = λ1·V_1 + λ2·V（族首层不混合）
        self.v_res = (ValueResidualGate(value_residual, init=value_residual_init,
                                        constant=value_residual_lambda)
                      if value_residual != 'none' else None)

    @classmethod
    def cache_type(cls):
        return KimiDeltaAttentionLayerCache

    def _conv(self, x, conv, cache):
        B, L, D = x.shape
        x = x.transpose(1, 2)
        if cache is None:
            cache = x.new_zeros(B, D, self.conv_size - 1)
        xc = torch.cat([cache, x], dim=-1)
        new_cache = xc[..., -(self.conv_size - 1):]
        return F.silu(conv(xc)).transpose(1, 2), new_cache

    def _chunk_rule(self):
        '''块内核入口：compile_op 时返回编译后的版本，失败则回落 eager。

        训练态若整层已交给 `torch.compile`（`compile_train`），算子会被 inline，
        这里直接返回 eager 版本，避免嵌套编译。
        '''
        if not self.compile_op:
            return chunk_kimi_delta_rule
        if self.compile_train and self.training:
            return chunk_kimi_delta_rule
        if self._compiled_chunk is None:
            try:
                self._compiled_chunk = torch.compile(
                    chunk_kimi_delta_rule, dynamic=False, mode=self.compile_op_mode)
            except Exception:                                  # 无 dynamo 的环境
                self.compile_op = False
                return chunk_kimi_delta_rule
        return self._compiled_chunk

    def _layer_compiled(self, key, mode):
        '''按 (key, mode) 取整层编译产物；mode 变化时重建。'''
        if (self._compiled_forward is not None and self._compiled_key == key
                and self._compiled_used_mode == mode):
            return self._compiled_forward
        try:
            compiled = torch.compile(self._forward_eager, mode=mode, fullgraph=False)
        except Exception:                                      # 无 dynamo 的环境
            return None
        self._compiled_forward = compiled
        self._compiled_key = key
        self._compiled_used_mode = mode
        return compiled

    def forward(self, hidden_states, attention_mask=None, output_attentions=False,
                position_emb=None, embedding_start=0, embedding_pos=None,
                past_key_value=None, value_residual_state=None) -> AttentionOutput:
        compiled = None
        if past_key_value is None:                             # 带 cache 的 decode 走 eager
            if self.training:
                if self.compile_train:
                    compiled = self._layer_compiled('train', self.compile_train_mode)
                    if compiled is None:
                        self.compile_train = False
            elif self.compile_forward:
                compiled = self._layer_compiled('eval', self.compile_mode)
                if compiled is None:
                    self.compile_forward = False
        if compiled is None:
            return self._forward_eager(
                hidden_states, attention_mask, output_attentions, position_emb,
                embedding_start, embedding_pos, past_key_value,
                value_residual_state)
        try:
            return compiled(
                hidden_states, attention_mask, output_attentions, position_emb,
                embedding_start, embedding_pos, past_key_value,
                value_residual_state)
        except Exception:                                      # 编译版执行失败 → 退回 eager
            if self.training:
                self.compile_train = False
            else:
                self.compile_forward = False
            self._compiled_forward = None
            self._compiled_key = None
            return self._forward_eager(
                hidden_states, attention_mask, output_attentions, position_emb,
                embedding_start, embedding_pos, past_key_value,
                value_residual_state)

    def _forward_eager(self, hidden_states, attention_mask=None, output_attentions=False,
                       position_emb=None, embedding_start=0, embedding_pos=None,
                       past_key_value=None, value_residual_state=None) -> AttentionOutput:
        B, L, _ = hidden_states.shape

        use_cache = past_key_value is not None
        if use_cache:
            if not isinstance(past_key_value, KimiDeltaAttentionLayerCache):
                raise TypeError(
                    f'KimiDeltaAttention requires KimiDeltaAttentionLayerCache, '
                    f'got {type(past_key_value).__name__}'
                )
            conv_cache = past_key_value.conv_state if past_key_value.conv_state is not None else (None, None, None)
            S0 = past_key_value.state
        else:
            conv_cache = (None, None, None)
            S0 = None

        q, cq = self._conv(self.q_proj(hidden_states), self.q_conv, conv_cache[0])
        k, ck = self._conv(self.k_proj(hidden_states), self.k_conv, conv_cache[1])
        v, cv = self._conv(self.v_proj(hidden_states), self.v_conv, conv_cache[2])

        q = q.view(B, L, self.num_heads, self.dk).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.dk).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.dv).transpose(1, 2)
        if self.v_res is not None:
            v = self.v_res(v, value_residual_state)
        q = F.normalize(q, dim=-1) * (self.dk ** -0.5)
        k = F.normalize(k, dim=-1)

        beta = torch.sigmoid(self.b_proj(hidden_states)).transpose(1, 2)   # [B,H,L]
        if self.allow_neg_eigval:
            beta = beta * 2
        # 逐通道 log 衰减：g = -exp(A_log) * softplus(f + dt_bias) <= 0
        g = self.f_proj(hidden_states).view(B, L, self.num_heads, self.dk)
        g = -self.A_log.exp().view(1, 1, -1, 1) * F.softplus(
            g + self.dt_bias.view(1, 1, self.num_heads, self.dk))
        g = g.transpose(1, 2)                                             # [B,H,L,dk]

        qf, kf, vf, bf, gf = (t.float() for t in (q, k, v, beta, g))
        if L == 1:
            o, S = recurrent_kimi_delta_rule(qf, kf, vf, bf, gf, S0)
        else:
            op = self._chunk_rule()
            if op is chunk_kimi_delta_rule:
                o, S = chunk_kimi_delta_rule(qf, kf, vf, bf, gf, S0, self.chunk_size)
            else:
                try:
                    o, S = op(qf, kf, vf, bf, gf, S0, self.chunk_size)
                except Exception:                          # 编译版报错 → 退回 eager
                    self.compile_op = False
                    self._compiled_chunk = None
                    o, S = chunk_kimi_delta_rule(qf, kf, vf, bf, gf, S0, self.chunk_size)

        o = o.to(hidden_states.dtype).transpose(1, 2)
        gate = self.g_proj(hidden_states).view(B, L, self.num_heads, self.dv)
        o = self.o_norm(o, gate).reshape(B, L, -1)
        output = self.o_proj(o)

        if use_cache:
            past_key_value.update(S, (cq, ck, cv), steps=L)
            return AttentionOutput(output=output, past_key_value=past_key_value)
        payload = {
            'state': S.detach(),
            'conv_state': tuple(c.detach() for c in (cq, ck, cv)),
        }
        return AttentionOutput(output=output, payload=payload)
