from codon import *
from codon.block.mlp import MLP


@dataclass
class MoEOutput:
    '''
    Output of the Mixture-of-Experts (MoE) model.

    Args:
        output (torch.Tensor): The final output tensor.
        aux_loss (Union[torch.Tensor, None]): The auxiliary loss for load balancing.
    '''
    output: torch.Tensor
    aux_loss: Union[torch.Tensor, None]

@dataclass
class MoEInfo:
    '''
    Parameter counts for the MoE model.

    Args:
        total_count (int): The total number of parameters.
        active_count (int): The number of active parameters.
    '''
    total_count: int
    active_count: int


class Expert(MLP):
    '''
    A single expert module in the Mixture-of-Experts architecture.
    Wraps the MLP module to provide consistent interface and default behavior.

    Attributes:
        See codon.block.mlp.MLP for attributes.
    '''
    def __init__(self, in_features: int, hidden_features: int, out_features: int, use_gate: bool = False, dropout: float = 0.1):
        '''
        Initialize the Expert module.

        Args:
            in_features (int): Number of input features.
            hidden_features (int): Number of hidden features.
            out_features (int): Number of output features.
            use_gate (bool, optional): Whether to use Gated MLP (e.g. SwiGLU). Defaults to False.
            dropout (float, optional): Dropout probability. Defaults to 0.1.
        '''
        super().__init__(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            use_gate=use_gate,
            dropout=dropout
        )


class MoE(BasicModel):
    '''
    Mixture-of-Experts (MoE) module.
    Includes support for shared experts and auxiliary loss for load balancing.

    Attributes:
        experts (nn.ModuleList): List of expert modules.
        shared_experts (nn.ModuleList, optional): List of shared expert modules.
        gate (nn.Linear): Gating network to route tokens to experts.
        use_gate (bool): Whether experts use gating mechanism.
    '''
    def __init__(
        self,
        model_dim: int,
        top_k: int,
        num_experts: int,
        num_shared_experts: int = 0,
        use_aux_loss: bool = False,
        use_gate: bool = False,
        hidden_features: Optional[int] = None
    ):
        '''
        Initialize the MoE module.

        Args:
            model_dim (int): The dimension of the model.
            top_k (int): Number of experts to route to for each token.
            num_experts (int): Total number of experts.
            num_shared_experts (int, optional): Number of shared experts. Defaults to 0.
            use_aux_loss (bool, optional): Whether to use auxiliary loss for load balancing. Defaults to False.
            use_gate (bool, optional): Whether to use Gated MLP for experts. Defaults to False.
            hidden_features (int, optional): 每个专家的中间维度，默认 `model_dim * 4`。
                细粒度专家（大量小专家）用它把单个专家做小：总参数不变时，专家数 ×m、
                每专家中间维 /m、top_k ×m 即 DeepSeekMoE 的切分方式。
        '''
        super().__init__()
        self.model_dim = model_dim
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.use_aux_loss = use_aux_loss
        self.use_gate = use_gate
        # 推理时 token 数不超过它就走定形派发（dense comb），形状静态、可进 CUDA Graph。
        self._dense_dispatch_tokens = 8

        self.hidden_features = hidden_features if hidden_features is not None else model_dim * 4
        hidden_dim = self.hidden_features

        self.experts = nn.ModuleList([
            Expert(model_dim, hidden_dim, model_dim, use_gate=use_gate) for _ in range(num_experts)
        ])

        self.shared_experts = None
        if num_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                Expert(model_dim, hidden_dim, model_dim, use_gate=use_gate) for _ in range(num_shared_experts)
            ])
        
        self.gate = nn.Linear(model_dim, num_experts, bias=False)
    
    def count_params(
        self,
        trainable_only: bool = False,
        active_only: bool = False,
        lora_only: bool = False,
        human_readable: bool = False,
        seen: set = None,
        **kwargs
    ) -> Union[int, str]:
        if seen is None:
            seen = set()

        if not active_only:
            return super().count_params(
                trainable_only=trainable_only,
                active_only=active_only,
                lora_only=lora_only,
                human_readable=human_readable,
                seen=seen,
                **kwargs
            )

        # active 口径 = 单次前向实际参与计算的参数：gate 与 shared_experts 处理全部 token
        # （整组计入），routed 专家每个 token 只激活 top_k 个。它衡量算力占用，与
        # requires_grad / lora 记账正交，故此处统一忽略 trainable_only/lora_only 过滤。
        total = self._count_params_recursive(
            self.gate,
            trainable_only=False,
            active_only=True,
            lora_only=False,
            seen=seen
        )

        if self.shared_experts is not None:
            total += self._count_params_recursive(
                self.shared_experts,
                trainable_only=False,
                active_only=True,
                lora_only=False,
                seen=seen
            )

        if len(self.experts) > 0:
            single_expert_params = self.experts[0].count_params(
                trainable_only=False,
                active_only=False,
                lora_only=False,
                human_readable=False,
                seen=seen
            )
            total += single_expert_params * self.top_k

        if human_readable:
            if total >= 1e9:
                return f'{total / 1e9:.2f}B'
            elif total >= 1e6:
                return f'{total / 1e6:.2f}M'
            elif total >= 1e3:
                return f'{total / 1e3:.2f}K'
            return str(total)

        return total

    @property
    def info(self) -> MoEInfo:
        '''
        Get parameter count information for the MoE module.

        Returns:
            MoEInfo: An object containing total and active parameter counts.
        '''
        def get_params_count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters())

        gate_params = get_params_count(self.gate)

        shared_params = 0
        if self.shared_experts is not None:
            shared_params = get_params_count(self.shared_experts)

        expert_params = 0
        if len(self.experts) > 0:
            expert_params = get_params_count(self.experts[0])

        total_routed_params = get_params_count(self.experts)
        
        active_routed_params = expert_params * self.top_k

        total_count = gate_params + shared_params + total_routed_params
        active_count = gate_params + shared_params + active_routed_params

        return MoEInfo(total_count=total_count, active_count=active_count)

    @staticmethod
    def _expert_forward(expert: nn.Module, x: torch.Tensor) -> torch.Tensor:
        '''
        单个专家的前向。对 gated-MLP 专家（`gate_proj` + `up_proj` + `down_proj`）
        把两个输入投影沿输出维拼成一次 GEMM：FLOPs 不变，但少一次 kernel、
        且 N 维翻倍（2560 → 4096 这类形状对 tensor core 更友好）。
        '''
        gate_proj = getattr(expert, 'gate_proj', None)
        up_proj = getattr(expert, 'up_proj', None)
        if gate_proj is None or up_proj is None:
            return expert(x)

        # int8 专家：QAT 把 gate_proj / up_proj 换成 Int8Linear 后，下面的 bf16
        # `torch.cat` 拼权重路径会绕开 int8（只读 bf16 master 权重），端到端等于
        # 没量化。这里改走一次 int8 GEMM 同时算 gate/up（激活只量化一次）。
        try:
            from codon.block.int8_linear import Int8Linear, fused_gate_up, int8_pair_enabled
        except Exception:                            # pragma: no cover - 理论上不会发生
            Int8Linear = None                        # type: ignore[assignment]
        if (Int8Linear is not None
                and isinstance(gate_proj, Int8Linear) and isinstance(up_proj, Int8Linear)
                and int8_pair_enabled(gate_proj, up_proj,
                                      rows=x.numel() // x.shape[-1])):
            gate, up = fused_gate_up(gate_proj, up_proj, x)
            return expert.down_proj(expert.act(gate) * up)

        if gate_proj.bias is None and up_proj.bias is None:
            bias = None
        elif gate_proj.bias is not None and up_proj.bias is not None:
            bias = torch.cat([gate_proj.bias, up_proj.bias], dim=0)
        else:
            return expert(x)                         # 混合 bias 情况不拼，保持语义

        weight = torch.cat([gate_proj.weight, up_proj.weight], dim=0)
        gate, up = F.linear(x, weight, bias).chunk(2, dim=-1)
        return expert.down_proj(expert.act(gate) * up)

    def _routed_forward(self, x_sorted: torch.Tensor, offsets) -> torch.Tensor:
        '''
        对**按专家排序后**的 token 逐专家前向。

        Args:
            x_sorted (torch.Tensor): [total_pairs, Dim]，第 e 个专家的 token 连续排在
                `[offsets[e-1], offsets[e])` 这一段。
            offsets (List[int]): `torch.cumsum(counts)` 的 python 列表。
        '''
        out = x_sorted.new_empty(x_sorted.shape[0], self.model_dim)
        for e, expert in enumerate(self.experts):
            start = offsets[e - 1] if e else 0
            end = offsets[e]
            if end <= start:
                continue                             # 该专家本轮没有 token
            out[start:end] = self._expert_forward(expert, x_sorted[start:end])
        return out

    def _routed_forward_dense(self, x_flat: torch.Tensor, topk_weights: torch.Tensor,
                              topk_indices: torch.Tensor) -> torch.Tensor:
        '''
        小 batch 的**定形**派发（decode / CUDA Graph 用）。

        每个专家都在全部 token 上跑一遍（FLOPs 是 `num_experts` 倍），再按 one-hot
        路由权重加权求和。代价换来的好处是：所有张量形状只取决于 `(num_experts, tokens)`
        这些**静态**量，没有 `argsort`、`bincount`、`offsets.tolist()`（它们要么是数据相关
        形状，要么是 D2H 同步）—— 这正是 `torch.cuda.CUDAGraph` 能 capture 的前提。
        decode 阶段本来就是 launch-bound，多算几倍 FLOPs 比多几十个 kernel 便宜。

        Args:
            x_flat: [T, Dim]，T 很小（decode 时为 1）。
            topk_weights: [T, K]，已归一化的路由权重。
            topk_indices: [T, K]，选中的专家号。

        Returns:
            torch.Tensor: [T, Dim] 的路由输出（不含 shared expert）。
        '''
        outs = torch.stack(
            [self._expert_forward(expert, x_flat) for expert in self.experts], dim=0
        )                                                        # [E, T, Dim]
        combine = x_flat.new_zeros(self.num_experts, x_flat.shape[0])   # [E, T]
        combine.scatter_(
            0,
            topk_indices.transpose(0, 1),
            topk_weights.transpose(0, 1).to(x_flat.dtype),
        )
        return torch.einsum('etd,et->td', outs, combine)

    def forward(self, x: torch.Tensor) -> MoEOutput:
        '''
        Forward pass of the MoE module.

        Args:
            x (torch.Tensor): Input tensor of shape [Batch, Seq, Dim].

        Returns:
            MoEOutput: Object containing the output tensor and optional auxiliary loss.
        '''
        original_shape = x.shape
        # [Batch, Seq, Dim] -> [Total_Tokens, Dim]
        x_flat = x.reshape(-1, self.model_dim)
        dtype = x_flat.dtype

        shared_output = torch.zeros_like(x_flat)
        if self.shared_experts is not None:
            for expert in self.shared_experts:
                shared_output = shared_output + self._expert_forward(expert, x_flat).to(dtype)

        # logits: [Total_Tokens, Num_Experts]
        router_logits = self.gate(x_flat)
        routing_probs = F.softmax(router_logits, dim=-1)

        # topk_weights: [Total_Tokens, Top_K]
        # topk_indices: [Total_Tokens, Top_K]
        topk_weights, topk_indices = torch.topk(routing_probs, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Auxiliary Loss / Load Balancing Loss
        aux_loss = None
        if self.use_aux_loss and self.training:
            density_1 = routing_probs.mean(dim=0)

            mask = torch.zeros_like(routing_probs)
            mask.scatter_(1, topk_indices, 1.0)
            density_1_proxy = mask.mean(dim=0)

            aux_loss = (self.num_experts * (density_1 * density_1_proxy).sum())

        # 统一到 x 的 dtype，避免 autocast/LoRA 混合精度下 index_add_ 目标/源 dtype 不一致
        routed_output = torch.zeros_like(x_flat, dtype=dtype)

        if not self.training and x_flat.shape[0] <= self._dense_dispatch_tokens:
            # decode：定形派发，可进 CUDA Graph（见 `_routed_forward_dense`）。
            routed_output = self._routed_forward_dense(x_flat, topk_weights, topk_indices)
            return MoEOutput(
                output=(routed_output + shared_output).reshape(original_shape),
                aux_loss=aux_loss,
            )

        # sorted bucketing：把 (token, 专家) 对按专家号稳定排序，每个专家的 token 就变成
        # 一段连续切片。相比「逐专家 torch.where 找下标」省掉 num_experts 次
        # 比较 + nonzero（后者还会触发 D2H 同步），也把末端的累加压成一次 index_add_。
        total_pairs = topk_indices.numel()
        if total_pairs > 0:
            flat_indices = topk_indices.reshape(-1)
            order = flat_indices.argsort(stable=True)
            pair_token = order // self.top_k                     # [total_pairs]
            pair_weight = topk_weights.reshape(-1)[order].to(dtype).unsqueeze(-1)
            counts = torch.bincount(flat_indices, minlength=self.num_experts)
            # 专家数很小，一次同步取边界比拼 8 次 .item() 便宜
            offsets = counts.cumsum(0).tolist()

            x_sorted = x_flat[pair_token]                        # [total_pairs, Dim]
            y_sorted = self._routed_forward(x_sorted, offsets)
            routed_output.index_add_(0, pair_token, y_sorted * pair_weight)

        final_output = routed_output + shared_output
        # [Batch, Seq, Dim]
        final_output = final_output.reshape(original_shape)
        return MoEOutput(output=final_output, aux_loss=aux_loss)
