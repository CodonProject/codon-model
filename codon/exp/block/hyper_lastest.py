'''
Kimi 线性 hybrid + Hyper-Connections 的实验 block。

一个 `BasicBlock` = 「3 个 KimiDeltaAttention 子层 + 1 个 GQA 子层」，四条子层的 FFN 默认都是 MoE；
整条残差主干被 Hyper-Connections（arXiv:2409.19606）换成 `num_streams` 条残差流（论文里叫
expansion rate，常用 2 / 4），每个子层的 attn / ffn 两个残差位置各有一个 HC。

三个变体按「block 在整体栈中的位置」区分（value residual 只挂在 GQA 子层上）：

    Prelude  写入 GQA 的 V_1（它是该 value 几何族的第一个执行到的层）
    Body     读取 V_1，与自己的 value 混合
    Coda     读取 V_1，并把 GQA 的 MoE 换成 dense SwiGLU FFN

数据形状约定：block 的输入输出都是超隐藏矩阵 `[n, B, L, d]`（n = num_streams），
`HyperStack` 负责在入口 `expand_streams`、出口 `reduce_streams` —— attention / cache /
MoE 都不需要感知残差流维度。
'''
from codon import *

from codon.block.attention import KimiDeltaAttention, MultiHeadAttention
from codon.block.hyper_connections import HyperConnectionBlock, HyperConnectionOutput
from codon.block.int8_linear import QATPolicy, apply_int8_qat_by_name, qat_summary
from codon.block.mlp import MLP
from codon.block.moe import MoE, MoEOutput
from codon.exp.block.moe import ParallelMoE
from codon.model.cache import build_cache
from codon.ops import ValueResidualState
from codon.ops.hyper_connections import expand_streams, reduce_streams


@dataclass
class BlockOutput:
    '''
    block / stack 的输出。

    Args:
        output (torch.Tensor): 超隐藏矩阵 [n, B, L, d]（stack 出口已经 reduce 成 [B, L, d]）。
        aux_loss (torch.Tensor, optional): 所有 MoE 子层的负载均衡损失之和，训练时非 None。
        attention_weights (List[torch.Tensor], optional): 每个子层的 attention 权重。
        past_key_values (List[BasicLayerCache], optional): 每个子层的 cache。
    '''
    output: torch.Tensor
    aux_loss: Optional[torch.Tensor] = None
    attention_weights: Optional[List[torch.Tensor]] = None
    past_key_values: Optional[List[Any]] = None


class DenseFFN(BasicModel):
    '''
    dense SwiGLU FFN，把 [B, L, d] 映射回 [B, L, d]，没有 aux_loss。

    与 `MoEFFN` 用同一套接口（`forward` 返回 tensor，`last_aux_loss` 恒为 None），
    这样 `Coda` 只需要换掉 GQA 子层的 ffn 实现。
    '''
    def __init__(self, dim: int, hidden_features: int = None, dropout: float = 0.0):
        super().__init__()
        self.mlp = MLP.SwiGLU(
            in_features=dim,
            hidden_features=hidden_features,
            dropout=dropout,
        )
        self.last_aux_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_aux_loss = None
        return self.mlp(x)


class MoEFFN(BasicModel):
    '''
    MoE FFN 包装：`codon.block.moe.MoE` 返回 `MoEOutput`，这里转成 tensor 并
    把 aux_loss 挂在 `last_aux_loss` 上，供 block 收集（与 HC 只吃 tensor 的接口一致）。

    专家数很大时自动换成 `ParallelMoE`（padded bmm，一次算完所有专家）：逐专家
    Python 循环在小 M 下每个专家只有几十个 token，launch 与 GEMM 效率都很差；
    实测 E=64（细粒度）时 `ParallelMoE` 快约 10×，E=8 时两者相当甚至略慢，
    所以由 `parallel_threshold`（默认 32）决定。
    '''
    def __init__(
        self,
        dim: int,
        top_k: int = 2,
        num_experts: int = 8,
        num_shared_experts: int = 1,
        use_aux_loss: bool = True,
        use_gate: bool = True,
        hidden_features: Optional[int] = None,
        dropout: float = 0.0,
        parallel_threshold: Optional[int] = 32,
    ):
        super().__init__()
        moe = MoE(
            model_dim=dim,
            top_k=top_k,
            num_experts=num_experts,
            num_shared_experts=num_shared_experts,
            use_aux_loss=use_aux_loss,
            use_gate=use_gate,
            hidden_features=hidden_features,
        )
        if parallel_threshold is not None and num_experts >= parallel_threshold:
            self.moe = ParallelMoE.from_moe(moe)
        else:
            self.moe = moe
        self.dropout = nn.Dropout(dropout)
        self.last_aux_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: MoEOutput = self.moe(x)
        self.last_aux_loss = output.aux_loss
        return self.dropout(output.output)


def _build_ffn(
    kind: str,
    dim: int,
    top_k: int = 2,
    num_experts: int = 8,
    num_shared_experts: int = 1,
    use_aux_loss: bool = True,
    use_gate: bool = True,
    hidden_features: Optional[int] = None,
    dropout: float = 0.0,
    parallel_threshold: Optional[int] = 32,
) -> BasicModel:
    '''`kind` 取 'moe' / 'dense'。'''
    if kind == 'dense':
        return DenseFFN(dim, hidden_features=hidden_features, dropout=dropout)
    if kind != 'moe':
        raise ValueError(f"ffn kind must be 'moe' or 'dense', got {kind!r}")
    return MoEFFN(
        dim,
        top_k=top_k,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        use_aux_loss=use_aux_loss,
        use_gate=use_gate,
        hidden_features=hidden_features,
        dropout=dropout,
        parallel_threshold=parallel_threshold,
    )


class Cell(BasicModel):
    '''
    一个 decoder 子层的骨架：`attn_norm -> attn -> (+residual)`、`ffn_norm -> ffn -> (+residual)`。

    `HyperConnectionBlock` 要求 inner 暴露 `attn_norm / attn / ffn_norm / ffn / dropout`，
    本类正好提供这五个属性；`attn` 直接是 `KimiDeltaAttention` / `MultiHeadAttention`，
    所以 `build_cache(cell.attn)` 与既有 cache 逻辑完全兼容。

    另外提供一个不带 HC 的普通残差 `forward`，方便做「有 / 无 HC」的对照。
    '''
    def __init__(
        self,
        dim: int,
        attn: BasicModel,
        ffn: BasicModel,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.model_dim = dim
        self.attn_norm = nn.RMSNorm(dim)
        self.attn = attn
        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn = ffn
        self.dropout = nn.Dropout(dropout)

    @property
    def aux_loss(self) -> Optional[torch.Tensor]:
        return getattr(self.ffn, 'last_aux_loss', None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: Any = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[Any] = None,
        value_residual_state: Optional[ValueResidualState] = None,
    ) -> torch.Tensor:
        '''普通 Pre-Norm 残差（不经过 HC），仅用于对照。'''
        attn_out = self.attn(
            hidden_states=self.attn_norm(hidden_states),
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            position_emb=position_emb,
            embedding_start=embedding_start,
            embedding_pos=embedding_pos,
            past_key_value=past_key_value,
            value_residual_state=value_residual_state,
        )
        hidden_states = hidden_states + self.dropout(attn_out.output)
        hidden_states = hidden_states + self.dropout(self.ffn(self.ffn_norm(hidden_states)))
        return hidden_states


class BasicBlock(BasicModel):
    '''
    3 kimi(moe) + 1 gqa(moe)
    with hc(exp=4)

    具体展开：

    * 前 `num_kda`（默认 3）个子层用 `KimiDeltaAttention`（KDA），最后 1 个子层用 `MultiHeadAttention`
      （GQA：`num_kv_heads < num_heads`）；
    * 每个子层两个残差位置各一个 `HyperConnectionBlock`，`layer_index` 从 `layer_offset` 起连续编号，
      因此 Eq.14 的 `a_m = e_{k mod num_streams}` 会在残差流之间轮转（同一 block 内 8 个连接点不重复读同一条流）；
    * value residual 只挂在 GQA 子层：KDA 的 value 几何（`head_k_dim × expand_v`）与 GQA（`kv_heads × head_dim`）
      不同，不参与同一族，否则会被迫做跨族投映。
    '''
    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        num_streams: int = 4,
        num_kda: int = 3,
        kda_head_k_dim: int = 128,
        kda_expand_v: float = 1.0,
        kda_compile_op: bool = False,
        kda_compile_op_mode: str = 'default',
        kda_compile_train: bool = False,
        kda_compile_train_mode: str = 'default',
        compile_train: bool = False,
        compile_train_mode: str = 'default',
        moe_top_k: int = 2,
        moe_num_experts: int = 8,
        moe_num_shared_experts: int = 1,
        moe_use_aux_loss: bool = True,
        moe_use_gate: bool = True,
        moe_hidden_features: Optional[int] = None,
        moe_parallel_threshold: Optional[int] = 32,
        gqa_ffn: str = 'moe',
        value_residual: str = 'learnable',
        value_residual_lambda: float = 2.0,
        value_residual_init: float = 0.5,
        dynamic: bool = True,
        dropout: float = 0.1,
        bias: bool = False,
        layer_offset: int = 0,
        qat: str = 'none',
    ):
        '''
        Args:
            dim: 模型维度 d（超隐藏矩阵每行宽度）。
            num_heads: attention 头数。
            num_kv_heads: GQA 的 KV 头数。
            num_streams: HC 的 expansion rate n（残差流条数）。
            num_kda: block 内 KDA 子层个数（`3 kimi + 1 gqa` 里的 3）。
            kda_head_k_dim: KDA 的 head_k 维度；`None` 则由 `dim // num_heads` 推出。
            kda_expand_v: KDA 的 value 扩展倍率。
            kda_compile_op: 用 torch.compile 包 KDA 的块内核（前向+反向，训练可用）。
                本机实测子层 fwd+bwd：L=512 13.2→6.2 ms、L=2048 29.4→15.8 ms。
            kda_compile_op_mode: 算子 torch.compile 的 mode（默认 'default'）。
            kda_compile_train: 训练态用 torch.compile 包整层 KDA 前向（含反向）——
                比只编译算子多融合 conv/norm/gating，实测子层 fwd+bwd
                L=512 15.4→5.3 ms、L=2048 35.9→14.0 ms。与 `kda_compile_op`
                同时开启时以整层编译为准。
            kda_compile_train_mode: 整层训练编译的 mode（默认 'default'）。
            compile_train: 训练态把**每个子层**（`HyperConnectionBlock`：attn + ffn + 残差流混合）
                单独包一层 torch.compile，eval/推理仍走 eager。比只编译 KDA 多覆盖 MoE 与 HC，
                实测单 block fwd+bwd：L=512 123.8→50.4 ms（2.45×）、L=2048 168.1→89.2 ms（1.89×）。
                开启后 `kda_compile_train` 自动关闭（避免嵌套编译）。
            compile_train_mode: 子层编译的 mode（默认 'default'）。
            moe_top_k / moe_num_experts / moe_num_shared_experts / moe_use_aux_loss / moe_use_gate: MoE FFN 配置。
            moe_hidden_features: 每个专家的中间维；`None` 时用 `MoE` 的默认 `dim * 4`。
                做细粒度小专家时设为 `dim // m`，同时把 `moe_num_experts` ×`m`、`moe_top_k` ×`m`，
                可保持激活参数量不变而总参数 ×`m`。
            moe_parallel_threshold: 专家数达到该值时 FFN 自动换成 `ParallelMoE`（padded bmm）；
                `None` 表示永远用逐专家循环的 `MoE`。细粒度专家（E≥32）建议保留默认 32；
                `qat != 'none'` 时强制用 `MoE`（`ParallelMoE` 的堆叠参数不支持 int8 替换）。
            gqa_ffn: GQA 子层用什么 FFN —— 'moe' 或 'dense'（Coda 用后者）。
            value_residual: GQA 子层的 value residual 模式（'none' / 'identity' / 'constant' / 'learnable'）。
            value_residual_lambda / value_residual_init: 对应 constant / learnable 模式的初始值。
            dynamic: HC 是否用动态版本（DHC，论文 Eq.10-13）。
            dropout: 子层内的 dropout。
            bias: attention 投影是否带 bias。
            layer_offset: 本 block 第一个 HC 连接的 `layer_index`，让 Eq.14 的轮转跨 block 连续。
            qat: int8 QAT 范围 —— `'none'`（默认，全 bf16）、`'ffn'`（只量化 FFN 投影）、
                `'all'`（FFN + attention 投影）。路由器、norm、HC/value-residual 参数永远保持 bf16。
        '''
        super().__init__()

        if num_kda < 1:
            raise ValueError(f'num_kda must be >= 1, got {num_kda}')

        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_streams = num_streams
        self.num_kda = num_kda
        self.num_sublayers = num_kda + 1
        self.gqa_ffn = gqa_ffn
        self.value_residual = value_residual
        self.layer_offset = int(layer_offset)

        ffn_kwargs = dict(
            top_k=moe_top_k,
            num_experts=moe_num_experts,
            num_shared_experts=moe_num_shared_experts,
            use_aux_loss=moe_use_aux_loss,
            use_gate=moe_use_gate,
            hidden_features=moe_hidden_features,
            dropout=dropout,
            parallel_threshold=(None if qat != 'none' else moe_parallel_threshold),
        )

        cells = []
        for _ in range(num_kda):
            cells.append(
                Cell(
                    dim=dim,
                    attn=KimiDeltaAttention(
                        hidden_size=dim,
                        num_heads=num_heads,
                        head_k_dim=kda_head_k_dim,
                        expand_v=kda_expand_v,
                        bias=bias,
                        dropout=dropout,
                        value_residual='none',
                        compile_op=kda_compile_op,
                        compile_op_mode=kda_compile_op_mode,
                        compile_train=(False if compile_train else kda_compile_train),
                        compile_train_mode=kda_compile_train_mode,
                    ),
                    ffn=_build_ffn('moe', dim, **ffn_kwargs),
                    dropout=dropout,
                )
            )

        cells.append(
            Cell(
                dim=dim,
                attn=MultiHeadAttention(
                    hidden_size=dim,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    use_qk_norm=True,
                    use_gate=True,
                    bias=bias,
                    dropout=dropout,
                    is_causal=True,
                    value_residual=value_residual,
                    value_residual_lambda=value_residual_lambda,
                    value_residual_init=value_residual_init,
                ),
                ffn=_build_ffn(gqa_ffn, dim, **ffn_kwargs),
                dropout=dropout,
            )
        )

        self.layers = nn.ModuleList([
            HyperConnectionBlock(
                inner=cell,
                dim=dim,
                num_streams=num_streams,
                block_index=self.layer_offset + i,
                dynamic=dynamic,
            )
            for i, cell in enumerate(cells)
        ])

        self.compile_train = bool(compile_train)
        self.compile_train_mode = compile_train_mode
        self._compiled_calls = []
        if compile_train:
            self.enable_compile_train(compile_train_mode)

        self.qat = qat
        if qat != 'none':
            self.apply_qat()

    def enable_compile_train(self, mode: str = 'default') -> int:
        '''
        把每个子层（`HyperConnectionBlock.forward`，即 attn + ffn + 残差流混合的整体）单独包一层
        `torch.compile(..., dynamic=False)`，只在训练态生效。

        与 `torch.compile(整模型)` 的区别：编译单元小、每张图只覆盖 1 个子层，峰值显存低、
        某个子层编译失败只影响它自己；代价是跨子层的常量折叠做不了，增益略低
        （单 block fwd+bwd：整模型式约 3×，子层式 2.45×）。

        实现上直接把 `layer.forward` 换成闭包（不改模块结构，因此 `state_dict` 的 key 不变）；
        编译在首次前向时惰性发生、每个输入形状一张图。编译执行抛异常时该子层永久回退 eager，
        不影响其它子层。

        Args:
            mode: torch.compile 的 mode（'default' / 'reduce-overhead' / 'max-autotune'）。

        Returns:
            int: 本次新编译的子层数（重复调用不会重复包）。
        '''
        if not hasattr(torch, 'compile'):
            raise RuntimeError('torch.compile is unavailable in this PyTorch build')
        count = 0
        for layer in self.layers:
            if getattr(layer, '_compiled_train_fn', None) is not None:
                continue
            eager_forward = layer.forward
            compiled_forward = torch.compile(eager_forward, dynamic=False, mode=mode)

            def forward(*args, _layer=layer, _eager=eager_forward,
                        _compiled=compiled_forward, **kwargs):
                if not _layer.training or getattr(_layer, '_compile_train_failed', False):
                    return _eager(*args, **kwargs)
                try:
                    return _compiled(*args, **kwargs)
                except Exception:
                    _layer._compile_train_failed = True
                    return _eager(*args, **kwargs)

            layer.forward = forward
            layer._compiled_train_fn = compiled_forward
            self._compiled_calls.append(compiled_forward)
            count += 1
        self.compile_train = True
        self.compile_train_mode = mode
        return count

    def apply_qat(self, policy: 'QATPolicy' = None) -> int:
        '''
        按策略把本 block 的 `nn.Linear` 换成 `Int8Linear`（in-place，可重复调用）。

        `qat='ffn'`：只量化每个子层的 FFN（专家 `fc1`/`fc2`、dense `gate_up_proj`/`down_proj`）；
        `qat='attn'`：只量化注意力投影（KDA 的 q/k/v/o、GQA 的 q/k/v/o）；
        `qat='ffn+attn'`：两者都量化；
        `qat='all'`：除路由器/norm/HC/value-residual 外的全部线性层。
        所有模式都跳过 MoE 路由器（`gate`）、norm、HC 混合参数与 value-residual 门。

        Returns:
            int: 被替换的层数。
        '''
        if policy is None:
            if self.qat == 'ffn':
                policy = QATPolicy.ffn()
            elif self.qat == 'attn':
                policy = QATPolicy.attention()
            elif self.qat in ('ffn+attn', 'attn+ffn'):
                policy = QATPolicy.ffn_and_attention()
            elif self.qat == 'all':
                policy = QATPolicy.full()
            else:
                raise ValueError(f"unknown qat mode: {self.qat!r}")
        return apply_int8_qat_by_name(self, policy=policy)

    def qat_summary(self) -> dict:
        '''量化覆盖情况（层数 / 参数占比 / 前几个层路径）。'''
        return qat_summary(self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: Any = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_values: Optional[List[Any]] = None,
        value_residual_state: Optional[ValueResidualState] = None,
    ) -> BlockOutput:
        '''
        Args:
            hidden_states: 超隐藏矩阵 [n, B, L, d]。
            past_key_values: 长度 `num_sublayers` 的 cache 列表（按子层顺序），None 表示不用 cache。

        Returns:
            BlockOutput: `output` 仍是 [n, B, L, d]。
        '''
        if hidden_states.shape[0] != self.num_streams:
            raise ValueError(
                f'expected {self.num_streams} residual streams, got {hidden_states.shape[0]}'
            )

        if past_key_values is None:
            past_key_values = [None] * self.num_sublayers
        if len(past_key_values) != self.num_sublayers:
            raise ValueError(
                f'expected {self.num_sublayers} caches (one per sublayer), '
                f'got {len(past_key_values)}'
            )

        streams = hidden_states
        aux_loss = None
        weights = [] if output_attentions else None
        new_caches = []

        for layer, layer_past in zip(self.layers, past_key_values):
            layer_out: HyperConnectionOutput = layer(
                hidden_states=streams,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=position_emb,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
                past_key_value=layer_past,
                value_residual_state=value_residual_state,
            )
            streams = layer_out.output

            cell_aux = layer.inner.aux_loss
            if cell_aux is not None:
                aux_loss = cell_aux if aux_loss is None else aux_loss + cell_aux
            if weights is not None and layer_out.attention_weights is not None:
                weights.append(layer_out.attention_weights)
            new_caches.append(layer_out.past_key_value)

        return BlockOutput(
            output=streams,
            aux_loss=aux_loss,
            attention_weights=weights,
            past_key_values=new_caches,
        )


class Prelude(BasicBlock):
    '''
    write gpa's value res
    '''
    role = 'prelude'

    def __init__(self, *args, **kwargs):
        kwargs['gqa_ffn'] = 'moe'
        super().__init__(*args, **kwargs)


class Body(BasicBlock):
    '''
    read gpq's value res
    '''
    role = 'body'

    def __init__(self, *args, **kwargs):
        kwargs['gqa_ffn'] = 'moe'
        super().__init__(*args, **kwargs)


class Coda(BasicBlock):
    '''
    replace gqa(moe) with gpa(dense ffn)
    read gpq's value res
    '''
    role = 'coda'

    def __init__(self, *args, **kwargs):
        kwargs['gqa_ffn'] = 'dense'
        super().__init__(*args, **kwargs)


class HyperStack(BasicModel):
    '''
    `Prelude + Body × (num_blocks - 2) + Coda` 的实验栈，负责三件 block 之外的事：

    1. 入口 `expand_streams`、出口 `reduce_streams`（论文 §2.1：入口复制 n 份，出口按行求和）；
    2. 每次 forward 新建一个 `ValueResidualState`，在整条栈上共享 —— Prelude 的 GQA 是族内
       第一个执行到的层，它把 V_1 写进去，Body / Coda 的 GQA 读出来混合。
       **state 的生命周期必须是一次 forward**：V_1 是「本段序列每个位置」的第一层 value，
       prefill 时它带 L 维，逐 token decode 时它只有 1 维，两者逐位置对齐，
       所以 decode 每一步都要新建 state（`generate()` 走 forward 天然满足）。
       若把一个 state 跨 decode 步复用，V_1 会冻结在第一步，结果与 prefill 不一致；
    3. 按子层顺序管理 cache（`alloc_cache()` 一次性建好，decode 时逐 token 复用）。

    关于 cache 与梯度：本仓的 `KVLayerCache.update` / `GatedDeltaAttentionLayerCache.update`
    写入时都会 `detach()`，属于推理专用，传了 cache 的前向无法回传到 k/v（或 delta-rule 状态）。
    因此 `use_cache` 默认 False —— 训练时别传 cache；推理时显式 `alloc_cache()` 并把结果
    `past_key_values=` 传进来。

    没有接 `ModelCache` / `MotifChord`：本类只用「cache 列表」这一层最薄的约定，
    方便独立做消融。

    `qat`（int8 QAT）：`'none'` 全 bf16；`'ffn'` 只量化 FFN 投影（推荐）；
    `'all'` 再加上 attention 投影。路由器 / norm / HC / value-residual 永远 bf16。
    '''
    def __init__(
        self,
        num_blocks: int = 8,
        dim: int = 768,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        num_streams: int = 4,
        num_kda: int = 3,
        value_residual: str = 'learnable',
        use_cache: bool = False,
        qat: str = 'none',
        **block_kwargs,
    ):
        super().__init__()

        if num_blocks < 2:
            raise ValueError(f'num_blocks must be >= 2 (Prelude + Coda), got {num_blocks}')

        self.num_blocks = num_blocks
        self.num_streams = num_streams
        self.num_kda = num_kda
        self.value_residual = value_residual
        self.use_cache = use_cache
        self.qat = qat

        common = dict(
            dim=dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            num_streams=num_streams,
            num_kda=num_kda,
            value_residual=value_residual,
            qat=qat,
        )
        common.update(block_kwargs)

        sublayers = num_kda + 1
        blocks = [Prelude(layer_offset=0, **common)]
        for i in range(1, num_blocks - 1):
            blocks.append(Body(layer_offset=i * sublayers, **common))
        blocks.append(Coda(layer_offset=(num_blocks - 1) * sublayers, **common))

        self.blocks = nn.ModuleList(blocks)
        self.dim = dim

    def alloc_cache(self) -> List[List[Any]]:
        '''为每个 block 的每个子层建一个 cache，形状与 `forward` 的 `past_key_values` 一致。'''
        return [
            [build_cache(layer.attn) for layer in block.layers]
            for block in self.blocks
        ]

    def qat_summary(self) -> dict:
        '''整栈的 int8 覆盖情况（层数 / 参数占比 / 前几个层路径）。'''
        return qat_summary(self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: Any = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_values: Optional[List[List[Any]]] = None,
        value_residual_state: Optional[ValueResidualState] = None,
    ) -> BlockOutput:
        '''
        Args:
            hidden_states: [B, L, d]。
            past_key_values: 与 `alloc_cache()` 同形状；None 且 `use_cache=True` 时本次 forward 内建一份
                             （推理 serve 时应由调用方持有并逐步复用）。

        Returns:
            BlockOutput: `output` 为 [B, L, d]（已 reduce）。
        '''
        streams = expand_streams(hidden_states, self.num_streams)

        if value_residual_state is None and self.value_residual != 'none':
            value_residual_state = ValueResidualState()

        if past_key_values is None and self.use_cache:
            past_key_values = self.alloc_cache()
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError(
                f'expected {len(self.blocks)} per-block cache lists, got {len(past_key_values)}'
            )

        aux_loss = None
        weights = [] if output_attentions else None
        new_caches = []

        for i, block in enumerate(self.blocks):
            block_past = None if past_key_values is None else past_key_values[i]
            out: BlockOutput = block(
                hidden_states=streams,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=position_emb,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
                past_key_values=block_past,
                value_residual_state=value_residual_state,
            )
            streams = out.output
            if out.aux_loss is not None:
                aux_loss = out.aux_loss if aux_loss is None else aux_loss + out.aux_loss
            if weights is not None and out.attention_weights is not None:
                weights.extend(out.attention_weights)
            new_caches.append(out.past_key_values)

        return BlockOutput(
            output=reduce_streams(streams),
            aux_loss=aux_loss,
            attention_weights=weights,
            past_key_values=new_caches,
        )
