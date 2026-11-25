from codon import *
from codon.block.mlp import MLP
from codon.block.moe import *
import copy


class ParallelExpert(nn.Module):
    '''
    把一组 routed expert 的权重堆叠成稠密张量，用一次 batched GEMM 算完。

    与 `codon/block/moe.py::MoE` 里逐专家 Python 循环相比，同样的数学，GPU 利用率高
    2~3 倍（实测见 `docs/block/moe_memory.md`）。权重布局：
        weight1 [E, in, inter]，inter = 2*hidden（use_gate）或 hidden
        weight2 [E, hidden, out]
    `use_gate=True` 时 weight1 内部前一半是 gate_proj、后一半是 up_proj（与
    `MLP.forward` 的 gate 分支一致：`down(act(gate(x)) * up(x))`）。

    Attributes:
        use_gate (bool): 是否使用门控 MLP（SwiGLU 风格）。
        num_experts (int): 专家数。
        weight1 (nn.Parameter): [E, in_features, inter_dim]。
        bias1 (Optional[nn.Parameter]): [E, inter_dim]。
        weight2 (nn.Parameter): [E, hidden_features, out_features]。
        bias2 (Optional[nn.Parameter]): [E, out_features]。
        act (nn.Module): 激活函数（从源专家复制，保证数值一致）。
        dropout (nn.Dropout): dropout（与 `MLP` 普通分支一致，作用在 act 之后）。
    '''

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        hidden_features: int,
        out_features: int,
        use_gate: bool = False,
        bias: bool = True,
    ) -> None:
        '''
        初始化堆叠专家权重。

        Args:
            num_experts (int): 专家数。
            in_features (int): 输入维度。
            hidden_features (int): 每个专家的中间维度。
            out_features (int): 输出维度。
            use_gate (bool): 是否使用门控 MLP。
            bias (bool): 线性层是否带 bias。
        '''
        super().__init__()
        self.use_gate = use_gate
        self.num_experts = num_experts
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features

        inter_dim = hidden_features * 2 if use_gate else hidden_features

        self.weight1 = nn.Parameter(torch.empty(num_experts, in_features, inter_dim))
        self.weight2 = nn.Parameter(torch.empty(num_experts, hidden_features, out_features))
        if bias:
            self.bias1 = nn.Parameter(torch.empty(num_experts, inter_dim))
            self.bias2 = nn.Parameter(torch.empty(num_experts, out_features))
        else:
            self.register_parameter('bias1', None)
            self.register_parameter('bias2', None)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(0.0)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        '''按 `nn.Linear` 的默认策略（Kaiming uniform）初始化每个专家。'''
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.weight1[i], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.weight2[i], a=math.sqrt(5))
        if self.bias1 is not None:
            for i in range(self.num_experts):
                bound = 1 / math.sqrt(self.in_features)
                nn.init.uniform_(self.bias1[i], -bound, bound)
                nn.init.uniform_(self.bias2[i], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        并行计算所有专家。

        Args:
            x (torch.Tensor): [E, capacity, in_features]，第 e 行是第 e 个专家的输入。

        Returns:
            torch.Tensor: [E, capacity, out_features]。
        '''
        h = torch.bmm(x, self.weight1)
        if self.bias1 is not None:
            h = h + self.bias1.unsqueeze(1)

        if self.use_gate:
            gate, val = h.chunk(2, dim=-1)
            h = self.act(gate) * val
        else:
            h = self.dropout(self.act(h))

        out = torch.bmm(h, self.weight2)
        if self.bias2 is not None:
            out = out + self.bias2.unsqueeze(1)
        return out


class ParallelMoE(BasicModel):
    '''
    细粒度(大量专家)MoE 的显存/速度友好实现。

    与 `codon/block/moe.py::MoE` 数学等价（可用 `ParallelMoE.from_moe(moe)` 迁移权重），
    但把「逐专家循环 + E 次 `torch.where`」换成「一次 argsort → 打包 → 单次 batched GEMM
    → `index_add_` 回散」，并提供三个显存开关：

    - `capacity_factor=None`（默认）：dropless，按该 batch 各专家真实最大 token 数开缓冲，
      不丢 token；设为浮点（如 1.25）则按 `T*top_k/E*factor` 截断，丢超出容量的 token。
    - `chunk_size`：把 token 切成若干块逐块做专家计算，把「专家 FFN 激活」峰值从
      `T*top_k` 降到 `chunk_size*top_k`（路由只算一次）。
    - `recompute`：用 activation checkpoint 包住每块的专家计算，反向重算前向，
      用 ~30% 时间换掉这部分激活（Megatron 的 `--recompute-modules moe_act` 思路）。

    Attributes:
        model_dim (int): 模型维度。
        top_k (int): 每个 token 路由到的专家数。
        num_experts (int): routed 专家数。
        hidden_features (int): 每个专家的中间维度（不再写死 `model_dim * 4`）。
        capacity_factor (Optional[float]): None = dropless；浮点 = 容量截断。
        chunk_size (Optional[int]): 专家计算的 token 分块大小；None = 不分块。
        recompute (bool): 是否对专家计算做 activation checkpoint。
        gate (nn.Linear): 路由网络。
        parallel_experts (ParallelExpert): 堆叠权重的并行专家。
        shared_experts (Optional[nn.ModuleList]): 共享专家（每个 token 都过）。
    '''

    def __init__(
        self,
        model_dim: int,
        top_k: int,
        num_experts: int,
        num_shared_experts: int = 0,
        use_aux_loss: bool = False,
        use_gate: bool = False,
        hidden_features: Optional[int] = None,
        capacity_factor: Optional[float] = None,
        chunk_size: Optional[int] = None,
        recompute: bool = False,
        bias: bool = True,
        dropout: float = 0.1,
    ) -> None:
        '''
        初始化 ParallelMoE。

        Args:
            model_dim (int): 模型维度。
            top_k (int): 每个 token 路由到的专家数。
            num_experts (int): routed 专家数。
            num_shared_experts (int): 共享专家数。
            use_aux_loss (bool): 是否在训练时计算 load-balancing aux loss。
            use_gate (bool): 专家是否使用门控 MLP。
            hidden_features (int, optional): 每个专家的中间维度，默认 `model_dim * 4`。
            capacity_factor (float, optional): None 表示 dropless；否则按容量截断。
            chunk_size (int, optional): 专家计算分块大小。
            recompute (bool): 是否对专家计算做 activation checkpoint。
            bias (bool): 专家线性层是否带 bias。
            dropout (float): 专家 dropout。
        '''
        super().__init__()
        self.model_dim = model_dim
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.use_aux_loss = use_aux_loss
        self.use_gate = use_gate
        self.hidden_features = hidden_features if hidden_features is not None else model_dim * 4
        self.capacity_factor = capacity_factor
        self.chunk_size = chunk_size
        self.recompute = recompute

        self.gate = nn.Linear(model_dim, num_experts, bias=False)
        self.parallel_experts = ParallelExpert(
            num_experts,
            model_dim,
            self.hidden_features,
            model_dim,
            use_gate=use_gate,
            bias=bias,
        )
        self.parallel_experts.dropout = nn.Dropout(dropout)

        self.shared_experts = None
        if num_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                MLP(
                    in_features=model_dim,
                    hidden_features=self.hidden_features,
                    out_features=model_dim,
                    bias=bias,
                    use_gate=use_gate,
                    dropout=dropout,
                ) for _ in range(num_shared_experts)
            ])

    @classmethod
    def from_moe(cls, moe: MoE, **kwargs) -> 'ParallelMoE':
        '''
        从等价的 `MoE`（逐专家循环实现）迁移权重，用于把已有 checkpoint 切到并行实现。

        Args:
            moe (MoE): 源 MoE 模块（`codon/block/moe.py`）。
            **kwargs: 覆盖 `ParallelMoE.__init__` 的其余参数
                      （常用：`capacity_factor`、`chunk_size`、`recompute`）。

        Returns:
            ParallelMoE: 与 `moe` 数学等价的并行实现（dropout / 激活函数一并复制）。
        '''
        expert0 = moe.experts[0]
        hidden_features = kwargs.pop('hidden_features', expert0.hidden_features)
        model = cls(
            model_dim=moe.model_dim,
            top_k=moe.top_k,
            num_experts=len(moe.experts),
            num_shared_experts=len(moe.shared_experts) if moe.shared_experts is not None else 0,
            use_aux_loss=moe.use_aux_loss,
            use_gate=moe.use_gate,
            hidden_features=hidden_features,
            bias=expert0.bias,
            dropout=expert0.dropout.p,
            **kwargs,
        )
        model = model.to(device=moe.gate.weight.device, dtype=moe.gate.weight.dtype)

        pe = model.parallel_experts
        with torch.no_grad():
            for i, expert in enumerate(moe.experts):
                if moe.use_gate:
                    # MLP 门控分支：down(act(gate_proj(x)) * up_proj(x))
                    pe.weight1[i].copy_(torch.cat([expert.gate_proj.weight, expert.up_proj.weight], dim=0).T)
                    pe.weight2[i].copy_(expert.down_proj.weight.T)
                    if pe.bias1 is not None:
                        pe.bias1[i].copy_(torch.cat([expert.gate_proj.bias, expert.up_proj.bias], dim=0))
                        pe.bias2[i].copy_(expert.down_proj.bias)
                else:
                    # MLP 普通分支：fc2(dropout(act(fc1(x))))
                    pe.weight1[i].copy_(expert.fc1.weight.T)
                    pe.weight2[i].copy_(expert.fc2.weight.T)
                    if pe.bias1 is not None:
                        pe.bias1[i].copy_(expert.fc1.bias)
                        pe.bias2[i].copy_(expert.fc2.bias)

            if moe.gate.weight.dim() == 2:
                model.gate.load_state_dict(moe.gate.state_dict())
            if model.shared_experts is not None:
                model.shared_experts.load_state_dict(moe.shared_experts.state_dict())

        # 激活函数 / dropout 直接复制，保证与源专家逐位一致
        pe.act = copy.deepcopy(expert0.act)
        pe.dropout = copy.deepcopy(expert0.dropout)
        return model

    def count_params(self, trainable_only: bool = False, active_only: bool = False, **kwargs) -> Union[int, str]:
        '''统计参数量；`active_only=True` 时 routed 专家按 `top_k` 折算。'''
        if not active_only:
            return super().count_params(trainable_only=trainable_only, active_only=False, **kwargs)

        total = self.gate.weight.numel()
        if self.shared_experts is not None:
            total += sum(p.numel() for p in self.shared_experts.parameters())
        routed = sum(p.numel() for p in self.parallel_experts.parameters())
        total += routed // self.num_experts * self.top_k
        return total

    @property
    def info(self) -> MoEInfo:
        '''总参数 / 激活参数。'''
        return MoEInfo(
            total_count=self.count_params(active_only=False),
            active_count=self.count_params(active_only=True),
        )

    def _expert_chunk(
        self,
        x_flat: torch.Tensor,
        flat_indices: torch.Tensor,
        flat_tokens: torch.Tensor,
    ):
        '''
        对一段 token 的 (token, expert) 对做 dropless 打包 + 并行专家计算 + 回散。

        Args:
            x_flat (torch.Tensor): [T, dim] 全部 token。
            flat_indices (torch.Tensor): [P] 每个对被路由到的专家 id。
            flat_tokens (torch.Tensor): [P] 每个对所属 token 的全局下标。

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: `(pair_outputs, original_indices)`，
            `pair_outputs` 是 [P', dim] 未加权的专家输出，`original_indices` 是它们的
            局部对下标（容量截断时 P' < P）。
        '''
        num_pairs = flat_indices.numel()
        num_experts = self.num_experts

        order = torch.argsort(flat_indices, stable=True)
        sorted_experts = flat_indices[order]
        sorted_tokens = flat_tokens[order]

        counts = torch.bincount(sorted_experts, minlength=num_experts)
        offsets = (counts.cumsum(0) - counts).to(sorted_experts.device)
        positions = torch.arange(num_pairs, device=flat_indices.device) - offsets[sorted_experts]

        if self.capacity_factor is None:
            capacity = int(counts.max().item())
            kept_order = order
        else:
            capacity = max(int(num_pairs / num_experts * self.capacity_factor), 4)
            keep = positions < capacity
            sorted_experts = sorted_experts[keep]
            sorted_tokens = sorted_tokens[keep]
            positions = positions[keep]
            kept_order = order[keep]

        buffer = x_flat.new_zeros(num_experts, capacity, self.model_dim)
        if self.recompute and self.training:
            # 让 buffer 带梯度历史，`torch.utils.checkpoint` 才认为输入需要梯度并真正重算
            buffer = buffer + self.parallel_experts.weight1.sum() * 0.0
        buffer[sorted_experts, positions] = x_flat.index_select(0, sorted_tokens)

        def _run(buffer: torch.Tensor, experts: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            out = self.parallel_experts(buffer)
            return out[experts, pos]

        if self.recompute and self.training:
            pair_outputs = torch.utils.checkpoint.checkpoint(
                _run, buffer, sorted_experts, positions, use_reentrant=False
            )
        else:
            pair_outputs = _run(buffer, sorted_experts, positions)
        return pair_outputs, kept_order

    def forward(self, x: torch.Tensor) -> MoEOutput:
        '''
        前向：路由 → （按 token 分块）并行专家 → 加权回散 → 加共享专家。

        Args:
            x (torch.Tensor): [Batch, Seq, Dim]。

        Returns:
            MoEOutput: 输出与可选 aux loss。
        '''
        original_shape = x.shape
        model_dim = self.model_dim
        x_flat = x.reshape(-1, model_dim)
        num_tokens = x_flat.shape[0]

        shared_output = torch.zeros_like(x_flat)
        if self.shared_experts is not None:
            for expert in self.shared_experts:
                shared_output = shared_output + expert(x_flat).to(x_flat.dtype)

        routing_probs = F.softmax(self.gate(x_flat), dim=-1)
        topk_weights, topk_indices = torch.topk(routing_probs, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        aux_loss = None
        if self.use_aux_loss and self.training:
            density = routing_probs.mean(dim=0)
            mask = torch.zeros_like(routing_probs).scatter_(1, topk_indices, 1.0)
            aux_loss = self.num_experts * (density * mask.mean(dim=0)).sum()

        flat_weights = topk_weights.reshape(-1)
        flat_indices = topk_indices.reshape(-1)
        flat_tokens = torch.arange(num_tokens, device=x.device).repeat_interleave(self.top_k)

        routed_output = torch.zeros(num_tokens, model_dim, dtype=torch.float32, device=x.device)
        chunk_size = self.chunk_size if self.chunk_size is not None else num_tokens
        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            lo, hi = start * self.top_k, end * self.top_k
            pair_outputs, pair_idx = self._expert_chunk(
                x_flat, flat_indices[lo:hi], flat_tokens[lo:hi]
            )
            target = lo + pair_idx
            routed_output.index_add_(
                0,
                flat_tokens[target],
                pair_outputs.float() * flat_weights[target].unsqueeze(-1),
            )

        final_output = routed_output.to(x_flat.dtype) + shared_output
        return MoEOutput(output=final_output.reshape(original_shape), aux_loss=aux_loss)
