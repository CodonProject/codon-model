from codon import *

from codon.block.norm import RMSNorm
from codon.ops import AttentionOutput
from codon.ops.hyper_connections import (
    expand_streams,
    reduce_streams,
    init_static_alpha,
    hyper_width_connection,
    hyper_depth_connection,
)


def _act(tanh: bool):
    return torch.tanh if tanh else (lambda x: x)


class HyperConnection(BasicModel):
    '''
    一条 Hyper-Connection（对应 decoder block 里的一个残差位置）。

    宽度连接把 n 条流加权成一个分支输入，分支算完后深度连接再把输出按 β 加回每一条流
    （论文 Eq.2-5）。静态 / 动态（论文 Eq.10-13）由 `dynamic` 开关控制；动态参数
    零初始化 + 小缩放，所以初始化时整层严格等价于 Pre-Norm 残差。

    Args:
        dim: 特征维度 d（超隐藏矩阵的每行宽度）。
        num_streams: 残差流条数 n（论文的 expansion rate）。
        layer_index: 该连接在层内的序号 k，用来初始化 a_m = e_{k mod n}（论文 Eq.14）。
        dynamic: 是否启用动态 HC（DHC）。
        tanh: 动态项是否过 tanh。
        alpha_scale / beta_scale: 动态宽度 / 深度项的初始缩放 s_α / s_β（论文取 1e-2 量级）。
        dropout: 分支输出在加回残差前的 dropout。
        norm: 计算动态参数前的归一化；默认 RMSNorm（论文用 LayerNorm，效果等价）。
    '''
    def __init__(
        self,
        dim: int,
        num_streams: int = 4,
        layer_index: int = 0,
        dynamic: bool = True,
        tanh: bool = True,
        alpha_scale: float = 1e-2,
        beta_scale: float = 1e-2,
        dropout: float = 0.0,
        norm: Optional[nn.Module] = None,
    ):
        super().__init__()

        if num_streams < 1:
            raise ValueError(f'num_streams must be >= 1, got {num_streams}')

        self.dim = dim
        self.num_streams = num_streams
        self.layer_index = int(layer_index)
        self.dynamic = bool(dynamic)
        self.tanh = bool(tanh)

        self.norm = norm if norm is not None else RMSNorm(dim)

        # 静态部分（论文 Eq.14）：a_m = e_{k mod n}，a_r = I，β = 1
        self.static_alpha = nn.Parameter(init_static_alpha(num_streams, self.layer_index))
        self.static_beta = nn.Parameter(torch.ones(num_streams))

        # 动态部分（论文 Eq.10-13）：零初始化，初始化时 tanh(0) = 0，动态项严格为 0
        if self.dynamic:
            self.dynamic_alpha_fn = nn.Parameter(torch.zeros(dim, num_streams + 1))
            self.dynamic_alpha_scale = nn.Parameter(torch.full((), float(alpha_scale)))
            self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim))
            self.dynamic_beta_scale = nn.Parameter(torch.full((), float(beta_scale)))
        else:
            self.register_parameter('dynamic_alpha_fn', None)
            self.register_parameter('dynamic_alpha_scale', None)
            self.register_parameter('dynamic_beta_fn', None)
            self.register_parameter('dynamic_beta_scale', None)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        streams: torch.Tensor,
        branch: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        '''
        Args:
            streams: [n, B, L, d] 当前超隐藏矩阵。
            branch: 接受 [B, L, d] 分支输入、返回 [B, L, d] 分支输出。

        Returns:
            [n, B, L, d] 更新后的超隐藏矩阵。
        '''
        if streams.shape[0] != self.num_streams:
            raise ValueError(
                f'expected {self.num_streams} residual streams, got {streams.shape[0]}'
            )

        normed = self.norm(streams)
        branch_input, residual_streams, beta = hyper_width_connection(
            streams=streams,
            normed=normed,
            static_alpha=self.static_alpha,
            dynamic_alpha_fn=self.dynamic_alpha_fn,
            dynamic_alpha_scale=self.dynamic_alpha_scale,
            tanh=self.tanh,
            static_beta=self.static_beta,
            dynamic_beta_fn=self.dynamic_beta_fn,
            dynamic_beta_scale=self.dynamic_beta_scale,
        )

        branch_output = branch(branch_input)

        return hyper_depth_connection(
            residual_streams, self.dropout(branch_output), beta
        )


@dataclass
class HyperConnectionOutput:
    '''超隐藏矩阵形状的输出；字段与 decoder 的 DecoderOutput 对齐，便于模型循环透传。'''
    output: torch.Tensor
    past_key_value: Optional[Any] = None
    attention_weights: Optional[torch.Tensor] = None
    payload: Optional[dict] = None


class HyperConnectionBlock(BasicModel):
    '''
    把一个 decoder block（`GDNDecoder` / `GQADecoder` 等）的两条残差连接
    （attention 与 FFN）替换成 Hyper-Connections。

    内部结构假设与 chord 的 decoder 一致：
        attn_norm -> attn -> dropout -> (+residual)
        ffn_norm  -> ffn  -> dropout -> (+residual)
    两条连接各有一个 `HyperConnection`，序号按 2·block_index 与 2·block_index + 1 递增，
    这样 a_m 的初始化会轮流读不同的流（论文 Eq.14 的 k mod n）。

    输入输出都是 [n, B, L, d] 的超隐藏矩阵；expand / reduce 由模型在循环外做一次。
    `attn` 直接暴露内层 attention，`build_cache(layer.attn)` 等既有逻辑无需感知包装。
    '''
    def __init__(
        self,
        inner: nn.Module,
        dim: int = None,
        num_streams: int = 4,
        block_index: int = 0,
        dynamic: bool = True,
        tanh: bool = True,
        alpha_scale: float = 1e-2,
        beta_scale: float = 1e-2,
        dropout: float = 0.0,
    ):
        super().__init__()

        # 允许传入 HybridDecoder 这类纯委托包装：一直往下拆到真正持有 attn/ffn 的 block，
        # 这样 checkpoint 里 branch 参数的 key 与不包装时一致（旧权重可直接加载）。
        block = inner
        while not hasattr(block, 'attn_norm'):
            if not hasattr(block, 'inner'):
                raise AttributeError(
                    f'HyperConnectionBlock expects a decoder block exposing '
                    f'attn_norm / ffn_norm, got {type(block).__name__}'
                )
            block = block.inner

        for name in ('attn_norm', 'attn', 'ffn_norm', 'ffn'):
            if not hasattr(block, name):
                raise AttributeError(
                    f'HyperConnectionBlock expects inner module to expose {name!r}'
                )

        self.inner = block
        self.attn = block.attn
        self.dim = int(dim if dim is not None else getattr(block, 'model_dim', 0) or 0)
        self.num_streams = int(num_streams)
        self.block_index = int(block_index)

        if self.dim <= 0:
            raise ValueError('HyperConnectionBlock requires a positive `dim`')

        self.hc_attn = HyperConnection(
            dim=self.dim,
            num_streams=self.num_streams,
            layer_index=2 * self.block_index,
            dynamic=dynamic, tanh=tanh,
            alpha_scale=alpha_scale, beta_scale=beta_scale,
            dropout=dropout,
        )
        self.hc_ffn = HyperConnection(
            dim=self.dim,
            num_streams=self.num_streams,
            layer_index=2 * self.block_index + 1,
            dynamic=dynamic, tanh=tanh,
            alpha_scale=alpha_scale, beta_scale=beta_scale,
            dropout=dropout,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: Any = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[Any] = None,
        value_residual_state: Optional[Any] = None,
    ) -> HyperConnectionOutput:
        '''
        Args:
            hidden_states: [n, B, L, d] 超隐藏矩阵（n = num_streams）。
            其余参数与内层 decoder block 完全一致（attention_mask / position_emb / cache 等）。

        Returns:
            HyperConnectionOutput：output 是 [n, B, L, d]，cache / 注意力权重取自
            内层 attention 的返回值。
        '''
        if hidden_states.shape[0] != self.num_streams:
            raise ValueError(
                f'expected hidden_states with {self.num_streams} residual streams, '
                f'got shape {tuple(hidden_states.shape)}'
            )

        inner = self.inner
        rope = position_emb if position_emb is not None else getattr(inner, 'rope_emb', None)
        attn_output_box = {}

        def attn_branch(branch_input: torch.Tensor) -> torch.Tensor:
            out = inner.attn(
                hidden_states=inner.attn_norm(branch_input),
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=rope,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
                past_key_value=past_key_value,
                value_residual_state=value_residual_state,
            )
            attn_output_box['output'] = out
            return inner.dropout(out.output)

        def ffn_branch(branch_input: torch.Tensor) -> torch.Tensor:
            return inner.dropout(inner.ffn(inner.ffn_norm(branch_input)))

        streams = self.hc_attn(hidden_states, attn_branch)
        streams = self.hc_ffn(streams, ffn_branch)

        attn_out: AttentionOutput = attn_output_box['output']
        return HyperConnectionOutput(
            output=streams,
            past_key_value=attn_out.past_key_value,
            attention_weights=attn_out.attention_weights,
            payload=attn_out.payload,
        )
