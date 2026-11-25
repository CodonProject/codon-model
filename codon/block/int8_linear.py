'''
INT8（W8A8）QAT 线性层。

前向走 `codon.ops.int8` 的融合 int8 GEMM，反向用 STE（straight-through
estimator）在 bf16 上算梯度——和标准 QAT 一样，量化被视为恒等映射：

    y = (x_i8 · w_i8) · s_x · s_w            # 前向：int8 tensor core
    dx = dy · W,  dw = dyᵀ · x                # 反向：全精度（STE）

两种反向存储策略：

- `save_int8_activations=False`（默认）：反向直接用 `x` 本身，梯度最准；
- `save_int8_activations=True`：前向保存 `x_i8` 与 per-token scale（1 B/元素，
  而非 bf16 的 2 B），反向现场反量化。省一半「该层输入激活」，代价是反向多一次
  反量化 pass，且梯度经过一次量化噪声。

注意（重要）：**本层本身不会减少参数量**——`weight` 仍是 bf16 Parameter，
梯度也是 bf16，这是 QAT 的固有开销。它省的是：

1. 前向 GEMM 的带宽与算力（本机实测 `M=8192, K=768, N=3072` 上 2.38× 于 bf16）；
2. `save_int8_activations=True` 时该层输入激活的一半；
3. 部署阶段可以把 `weight` 一次性量化成 int8 常量（4× 更小的权重），
   推理时零反量化开销（见 `export_int8_weight`）。

MoE 场景：每个专家的 `fc1`/`fc2` 各自是 `Int8Linear` 时，前向自动变成
「按专家分段的小 `M` int8 GEMM」；`M` 小时请把 `BLOCK_M` 降下来（见
`codon.ops.int8._triton_launch` 的默认值）。
'''

from codon import *

from codon.ops.int8 import (
    HAS_TRITON,
    _MIN_K_ALIGN as _INT8_K_ALIGN,
    dequantize,
    int8_gemm,
    quantize_per_channel,
    quantize_per_token,
)

__all__ = [
    'Int8Linear',
    'QATPolicy',
    'apply_int8_qat',
    'apply_int8_qat_by_name',
    'export_int8_weight',
    'int8_fast_path_enabled',
    'qat_summary',
]

# 输出维低于该阈值时，量化开销（per-token 激活 + per-channel 权重）大于 GEMM 收益。
# 实测 N=192（GQA 的 k/v 投影）只有 0.78–1.06×，N>=768（q/o 投影、FFN）是 1.44–1.76×。
_INT8_MIN_OUT_FEATURES = 256

# 冻结路径的「行数下限」：int8 前向至少要发 3–4 个 kernel（激活量化 + GEMM +
# 反量化 epilogue），WDDM 上每次 launch ≈ 40–50 µs，M 小时 bf16 的单个
# `F.linear` 反而更快。实测（RTX 5070 Laptop，专家 gate+up + down，冻结权重）：
# M ≤ 512 时 int8 慢 3–8×、M=1024 时 1.33×、M=2048 时 2.0×、M=4096 时 2.24×，
# 交叉点取 1024 行。`force_int8=True` 可绕过该下限。
_INT8_FROZEN_MIN_ROWS = 1024


def int8_fast_path_enabled(in_features: int, out_features: int) -> bool:
    '''
    判断某个线性层是否值得走 int8 GEMM（只看形状，不看 batch）。

    实测（RTX 5070 Laptop，bf16 输入，`M = 1536 / 4096 / 8192`）：

    - `N = 768`（q_proj / o_proj）：**1.44–1.76×**；
    - `N = 3072`（专家 FFN）：**1.75–2.38×**；
    - `N = 192`（GQA 的 k/v 投影）：0.78–1.06×——per-token 激活量化约 23 µs，
      而 bf16 GEMM 本身只有 19–85 µs，量化的固定成本把收益吃掉了；
    - `K % 16 != 0` 时 int8 tensor core kernel 不可用，会退化成
      「反量化 + bf16 matmul」（实测比直接 bf16 慢 1.8×）。
    '''
    return out_features >= _INT8_MIN_OUT_FEATURES and in_features % _INT8_K_ALIGN == 0


@dataclass
class QATPolicy:
    '''
    按**模块路径**决定哪些 `nn.Linear` 量化。

    默认策略「只量化 FFN，其余保持 bf16」：

    - `include=('ffn',)`：命中 `...ffn...` 路径的线性层才量化（专家 FFN / dense FFN）；
    - `exclude`：注意力投影、embedding/head、norm、value-residual 门、HC 混合参数一律保持 bf16；
    - 叶子名是 `gate` / `router` 的一律跳过（MoE 路由器必须高精度，否则 top-k 会被量化噪声打乱）。

    需要更激进的配置时传 `include=('ffn', 'attn')` 这类组合；想全量化就 `include=('',)`。
    '''

    include: Tuple[str, ...] = ('ffn',)
    exclude: Tuple[str, ...] = (
        'attn',
        'attention',
        'router',
        'embed',
        'head',
        'norm',
        'v_res',
        'hc_',
        'lm_head',
    )
    save_int8_activations: bool = False
    # 强制走 int8 GEMM，忽略 `int8_fast_path_enabled` 的窄层启发式（测试 / 对照用）
    force_int8: bool = False

    @classmethod
    def ffn(cls, save_int8_activations: bool = False,
            force_int8: bool = False) -> 'QATPolicy':
        '''只量化 FFN（专家 FFN / dense FFN）。默认策略，通常也是精度最划算的。'''
        return cls(save_int8_activations=save_int8_activations, force_int8=force_int8)

    @classmethod
    def attention(cls, save_int8_activations: bool = False,
                  force_int8: bool = False) -> 'QATPolicy':
        '''
        只量化注意力投影（`q_proj` / `k_proj` / `v_proj` / `o_proj`）。

        QK-norm、RoPE、输出门（`g_proj` 走 sigmoid）、KV cache 都保持高精度：
        门控和 softmax 前的归一化对量化噪声最敏感，收益却最小。
        '''
        return cls(
            include=('attn', 'attention'),
            exclude=('router', 'g_proj', 'embed', 'head', 'norm', 'v_res', 'hc_', 'lm_head'),
            save_int8_activations=save_int8_activations,
            force_int8=force_int8,
        )

    @classmethod
    def ffn_and_attention(cls, save_int8_activations: bool = False,
                          force_int8: bool = False) -> 'QATPolicy':
        '''FFN + 注意力投影都量化（KV/QK-norm/门控/embedding 仍保持高精度）。'''
        return cls(
            include=('ffn', 'attn', 'attention'),
            exclude=('router', 'g_proj', 'embed', 'head', 'norm', 'v_res', 'hc_', 'lm_head'),
            save_int8_activations=save_int8_activations,
            force_int8=force_int8,
        )

    @classmethod
    def full(cls, save_int8_activations: bool = False,
             force_int8: bool = False) -> 'QATPolicy':
        '''除 embedding/head、路由器、value-residual 门与 HC 参数外，所有线性层都量化。'''
        return cls(
            include=('',),
            exclude=('router', 'embed', 'head', 'lm_head', 'v_res', 'hc_'),
            save_int8_activations=save_int8_activations,
            force_int8=force_int8,
        )

    def should_quantize(self, path: str) -> bool:
        leaf = path.rsplit('.', 1)[-1]
        if leaf in ('gate', 'router'):
            return False
        if any(key in path for key in self.exclude):
            return False
        return any(key in path for key in self.include)


def apply_int8_qat_by_name(module: nn.Module, policy: QATPolicy = None) -> int:
    '''
    按 `QATPolicy` 用**完整路径**替换 `nn.Linear`（in-place）。

    与 `apply_int8_qat` 的区别：后者只看叶子名，适合「一把梭」；
    前者看全路径，能表达「FFN 量化、attention 不量化」这种选择性策略。

    替换过程在 `torch.random.fork_rng()` 里进行：`Int8Linear.__init__` 会初始化权重
    （随后又被 `from_linear` 覆盖），这些多余的随机数消耗会平移全局 RNG，导致
    「同 seed 的 QAT 模型与 baseline 模型后续层权重不同」，使数值对照失去意义。

    Args:
        module: 任意 `nn.Module`。
        policy: 选择策略，默认 `QATPolicy()`。

    Returns:
        int: 被替换的层数。
    '''
    policy = policy if policy is not None else QATPolicy()
    targets = [
        name
        for name, child in module.named_modules()
        if isinstance(child, nn.Linear) and policy.should_quantize(name)
    ]
    with torch.random.fork_rng(devices=[]):
        for name in targets:
            parent_path, _, leaf = name.rpartition('.')
            parent = module.get_submodule(parent_path) if parent_path else module
            old = getattr(parent, leaf)
            setattr(
                parent,
                leaf,
                Int8Linear.from_linear(
                    old,
                    save_int8_activations=policy.save_int8_activations,
                    force_int8=policy.force_int8,
                ),
            )
    return len(targets)


@torch.no_grad()
def qat_summary(module: nn.Module) -> dict:
    '''
    统计量化覆盖情况（用于日志/自检）。

    Returns:
        dict: `int8_layers`（层数）、`int8_params`（被量化层的 bf16 master 参数量）、
        `total_params`、`ratio`（被量化层参数占比）、`layers`（前 8 个层的路径）。
    '''
    int8_modules = [(n, m) for n, m in module.named_modules() if isinstance(m, Int8Linear)]
    n_int8 = sum(p.numel() for _, m in int8_modules for p in m.parameters())
    n_total = sum(p.numel() for p in module.parameters())
    return {
        'int8_layers': len(int8_modules),
        'int8_params': int(n_int8),
        'total_params': int(n_total),
        'ratio': (n_int8 / n_total) if n_total else 0.0,
        'layers': [n for n, _ in int8_modules[:8]],
    }


class _Int8Matmul(torch.autograd.Function):
    '''`y = x @ Wᵀ` 的 int8 前向 + STE 反向。bias 在外部相加（便于 autograd）。'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, save_int8: bool):
        in_features = weight.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        wq, sw = quantize_per_channel(weight)
        out = int8_gemm(xq, wq, sx, sw)
        if save_int8:
            ctx.save_for_backward(xq, sx, wq, sw)
        else:
            ctx.save_for_backward(x2, weight)
        ctx.save_int8 = bool(save_int8)
        return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.save_int8:
            xq, sx, wq, sw = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weight = dequantize(wq, sw, dtype=torch.bfloat16)
        else:
            x2, weight = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_weight = dy.transpose(0, 1) @ x2.to(weight.dtype)
        grad_x = dy @ weight
        return grad_x.reshape(*grad_output.shape[:-1], weight.shape[1]), grad_weight, None


class _Int8MatmulFrozen(torch.autograd.Function):
    '''推理/冻结路径：权重已是 int8 常量，只量化激活，梯度不回传到权重。'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight_i8: torch.Tensor, weight_scale: torch.Tensor):
        in_features = weight_i8.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int8_gemm(xq, weight_i8, sx, weight_scale.reshape(-1, 1))
        ctx.save_for_backward(weight_i8, weight_scale)
        return out.to(x.dtype).reshape(*x.shape[:-1], weight_i8.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_i8, weight_scale = ctx.saved_tensors
        weight = dequantize(weight_i8, weight_scale.reshape(-1, 1), dtype=torch.bfloat16)
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_x = (dy @ weight).reshape(*grad_output.shape[:-1], weight.shape[1])
        return grad_x, None, None


class Int8Linear(BasicModel):
    '''
    W8A8 quantized linear layer with STE backward.

    Args:
        in_features (int): 输入维度。
        out_features (int, optional): 输出维度，默认等于 `in_features`。
        bias (bool, optional): 是否带 bias（bias 以 bf16 相加，不量化）。
        save_int8_activations (bool, optional): 反向是否只保存 int8 输入
            （省一半激活显存，梯度略微失真）。默认 False。
        force_int8 (bool, optional): 即使形状不划算也强制走 int8 GEMM
            （默认按 `int8_fast_path_enabled` 自动判断；`freeze()` 后总是走 int8）。

    Attributes:
        weight (nn.Parameter): `[out_features, in_features]`，bf16 master 权重。
        bias (nn.Parameter, optional): `[out_features]`。
        last_scale_stats (dict): 最近一次前向的量化尺度统计（调试用）。
    '''

    def __init__(
        self,
        in_features: int,
        out_features: int = None,
        bias: bool = True,
        save_int8_activations: bool = False,
        force_int8: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features if out_features is not None else in_features
        self.save_int8_activations = save_int8_activations
        self.force_int8 = bool(force_int8)
        self.weight = nn.Parameter(torch.empty(self.out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter('bias', None)
        self.last_scale_stats = {}
        self._frozen = False
        self.register_buffer('weight_i8', None, persistent=False)
        self.register_buffer('weight_scale', None, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        '''与 `nn.Linear` 相同的初始化。'''
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._frozen:
            rows = hidden_states.numel() // self.in_features
            if not self.force_int8 and rows < _INT8_FROZEN_MIN_ROWS:
                # 小 M（decode / 短 prefill）：int8 的 3–4 次 launch 比 bf16 单次
                # `F.linear` 还贵（实测 M ≤ 512 慢 3–8×），退回 master 权重。
                out = F.linear(hidden_states, self.weight.detach(), None)
            else:
                # 部署路径：权重已是 int8 常量，只能走 int8 GEMM。
                out = _Int8MatmulFrozen.apply(hidden_states, self.weight_i8, self.weight_scale)
        elif self.force_int8 or int8_fast_path_enabled(self.in_features, self.out_features):
            out = _Int8Matmul.apply(hidden_states, self.weight, self.save_int8_activations)
        else:
            # 形状不划算（或 K 不对齐）：用 bf16 master 权重直算，见 `int8_fast_path_enabled`。
            out = F.linear(hidden_states, self.weight, None)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def freeze(self):
        '''把 bf16 权重量化成 int8 常量并缓存，之后前向跳过权重量化。

        典型用法：QAT 训练结束后调用 `freeze()`，再跑推理/评测。
        冻结后 `weight` 仍保留：行数小于 `_INT8_FROZEN_MIN_ROWS`（decode / 短
        prefill）时会用它走 bf16 `F.linear`，避免 int8 的多次 launch 开销；
        其余情况只读 int8 常量。
        '''
        q, s = quantize_per_channel(self.weight.detach())
        self.weight_i8 = q
        self.weight_scale = s
        self._frozen = True
        return self

    @torch.no_grad()
    def unfreeze(self):
        '''回到 QAT（每步从 bf16 master 权重量化）。'''
        self.weight_i8 = None
        self.weight_scale = None
        self._frozen = False
        return self

    @classmethod
    def from_linear(cls, linear: nn.Linear, save_int8_activations: bool = False,
                    force_int8: bool = False):
        '''从已有 `nn.Linear` 拷贝权重构造，保证替换前后输出一致（仅差量化噪声）。

        构造过程中的随机初始化在 `torch.random.fork_rng()` 里跑，**不消耗全局 RNG**：
        否则「同 seed 的 QAT 模型与 baseline 模型」后续层权重会不同，数值对照就没意义了。
        '''
        with torch.random.fork_rng(devices=[]):
            layer = cls(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                save_int8_activations=save_int8_activations,
                force_int8=force_int8,
            )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)
        layer = layer.to(device=linear.weight.device, dtype=linear.weight.dtype)
        return layer

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, out_features={self.out_features}, '
            f'bias={self.bias is not None}, save_int8_activations={self.save_int8_activations}'
        )


def export_int8_weight(layer: Int8Linear):
    '''
    把 bf16 master 权重压成 int8 常量，供推理使用。

    Returns:
        (weight_i8, weight_scale, bias)：`weight_i8` 为 int8 `[out, in]`，
        `weight_scale` 为 `[out, 1]`（float32），`bias` 原样（可能为 None）。
    '''
    wq, sw = quantize_per_channel(layer.weight.detach())
    bias = layer.bias.detach() if layer.bias is not None else None
    return wq, sw, bias


class _Int8MatmulPair(torch.autograd.Function):
    '''
    `[gate; up] = x @ cat([Wg, Wu])ᵀ` 的 int8 前向 + STE 反向。

    与两次 `_Int8Matmul` 相比：激活只量化一次、GEMM 只发一次，且 N 维翻倍
    （`hidden → 2*hidden`）对 tensor core 更友好 —— 这是 MoE 专家 gated-MLP 的
    关键融合点（`MoE._expert_forward` 里同一份输入要喂 gate/up 两个投影）。
    '''

    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_weight: torch.Tensor, up_weight: torch.Tensor,
                save_int8: bool):
        in_features = gate_weight.shape[1]
        n_gate = gate_weight.shape[0]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        wq_g, sw_g = quantize_per_channel(gate_weight)
        wq_u, sw_u = quantize_per_channel(up_weight)
        wq = torch.cat([wq_g, wq_u], dim=0)                    # [2N, K] int8
        sw = torch.cat([sw_g, sw_u], dim=0).reshape(-1, 1)     # [2N, 1]
        out = int8_gemm(xq, wq, sx, sw)
        if save_int8:
            ctx.save_for_backward(xq, sx, wq, sw)
        else:
            ctx.save_for_backward(x2, gate_weight, up_weight)
        ctx.save_int8 = bool(save_int8)
        ctx.n_gate = int(n_gate)
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        if ctx.save_int8:
            xq, sx, wq, sw = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weights = dequantize(wq, sw, dtype=torch.bfloat16)
            n_gate = ctx.n_gate
            gate_weight, up_weight = weights[:n_gate], weights[n_gate:]
        else:
            x2, gate_weight, up_weight = ctx.saved_tensors
        dtype = gate_weight.dtype
        x_t = x2.to(dtype)
        dg = grad_gate.reshape(-1, grad_gate.shape[-1]).to(dtype)
        du = grad_up.reshape(-1, grad_up.shape[-1]).to(dtype)
        grad_x = dg @ gate_weight + du @ up_weight
        grad_gate_weight = dg.transpose(0, 1) @ x_t
        grad_up_weight = du.transpose(0, 1) @ x_t
        return (grad_x.reshape(*grad_gate.shape[:-1], x2.shape[1]),
                grad_gate_weight, grad_up_weight, None)


class _Int8MatmulPairFrozen(torch.autograd.Function):
    '''冻结版：权重已是 int8 常量，只量化激活；梯度只回传到输入。'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight_i8: torch.Tensor, weight_scale: torch.Tensor,
                n_gate: int):
        in_features = weight_i8.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int8_gemm(xq, weight_i8, sx, weight_scale.reshape(-1, 1))
        ctx.save_for_backward(weight_i8, weight_scale)
        ctx.n_gate = int(n_gate)
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        weight_i8, weight_scale = ctx.saved_tensors
        weight = dequantize(weight_i8, weight_scale.reshape(-1, 1), dtype=torch.bfloat16)
        n_gate = ctx.n_gate
        dtype = weight.dtype
        dg = grad_gate.reshape(-1, grad_gate.shape[-1]).to(dtype)
        du = grad_up.reshape(-1, grad_up.shape[-1]).to(dtype)
        grad_x = dg @ weight[:n_gate] + du @ weight[n_gate:]
        return grad_x.reshape(*grad_gate.shape[:-1], weight.shape[1]), None, None, None


def int8_pair_enabled(gate_proj: 'Int8Linear', up_proj: 'Int8Linear',
                      rows: int = None) -> bool:
    '''
    两个投影是否都该走 int8 快路径（冻结后看行数下限；否则看形状启发式）。

    Args:
        rows: 激活的行数（`x.numel() // x.shape[-1]`）；冻结层在 `rows` 小于
            `_INT8_FROZEN_MIN_ROWS` 时会退回 bf16（launch 开销主导）。
    '''
    def _ok(layer: 'Int8Linear') -> bool:
        if layer.force_int8:
            return True
        if layer._frozen:
            return rows is None or rows >= _INT8_FROZEN_MIN_ROWS
        return int8_fast_path_enabled(layer.in_features, layer.out_features)
    return _ok(gate_proj) and _ok(up_proj)


def fused_gate_up(gate_proj: 'Int8Linear', up_proj: 'Int8Linear', x: torch.Tensor):
    '''
    一次 int8 GEMM 同时算 gated-MLP 的 gate / up 两个投影（含 bias）。

    冻结的两个投影在行数过小（见 `_INT8_FROZEN_MIN_ROWS`）时退回 bf16 的
    拼接 GEMM —— 语义相同，只是不走 int8 kernel。

    Args:
        gate_proj, up_proj: 同形状的 `Int8Linear`（`in_features` 必须一致）。
        x: [..., in_features]。

    Returns:
        (gate, up)，形状均为 `[..., out_features]`。
    '''
    rows = x.numel() // x.shape[-1]
    if (gate_proj._frozen and up_proj._frozen
            and not (gate_proj.force_int8 or up_proj.force_int8)
            and rows < _INT8_FROZEN_MIN_ROWS):
        weight = torch.cat([gate_proj.weight.detach(), up_proj.weight.detach()], dim=0)
        gate, up = F.linear(x, weight).chunk(2, dim=-1)
        if gate_proj.bias is not None:
            gate = gate + gate_proj.bias.to(gate.dtype)
        if up_proj.bias is not None:
            up = up + up_proj.bias.to(up.dtype)
        return gate, up
    if gate_proj._frozen and up_proj._frozen:
        weight_i8 = torch.cat([gate_proj.weight_i8, up_proj.weight_i8], dim=0)
        weight_scale = torch.cat([gate_proj.weight_scale, up_proj.weight_scale], dim=0)
        gate, up = _Int8MatmulPairFrozen.apply(x, weight_i8, weight_scale,
                                              gate_proj.out_features)
    else:
        gate, up = _Int8MatmulPair.apply(
            x, gate_proj.weight, up_proj.weight,
            gate_proj.save_int8_activations or up_proj.save_int8_activations,
        )
    if gate_proj.bias is not None:
        gate = gate + gate_proj.bias.to(gate.dtype)
    if up_proj.bias is not None:
        up = up + up_proj.bias.to(up.dtype)
    return gate, up


def apply_int8_qat(module: nn.Module, skip_keys=('router',)) -> int:
    '''
    递归把 `nn.Linear` 换成 `Int8Linear`（in-place），跳过名字里含 `skip_keys`
    的层，以及名字正好是 `gate` 的层——MoE 的路由器必须留在高精度，否则
    top-k 选择会被量化噪声打乱。（注意 `gate_up_proj` 这类 FFN 内部投影不算路由器。）

    Args:
        module: 任意 `nn.Module`。
        skip_keys: 命中这些子串的属性名不替换。

    Returns:
        int: 被替换的层数。
    '''
    replaced = 0
    with torch.random.fork_rng(devices=[]):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                if name == 'gate' or any(key in name for key in skip_keys):
                    continue
                setattr(module, name, Int8Linear.from_linear(child))
                replaced += 1
            else:
                replaced += apply_int8_qat(child, skip_keys=skip_keys)
    return replaced
