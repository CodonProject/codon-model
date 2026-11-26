from codon import *
from codon.block.mlp import MLP

# `torch._grouped_mm` 是唯一一个「一次 launch 做完按专家分组 GEMM」的现成算子；
# 本机的 torch 版本里它只支持前向（反向会报 Invalid strides），所以只在 no_grad 下用。
_HAS_GROUPED_MM = hasattr(torch, '_grouped_mm')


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
        hidden_features: Optional[int] = None,
        grouped_gemm: bool = True,
        grouped_max_tokens: int = 1024,
        grouped_train: bool = True,
        grouped_train_max_tokens: int = 1024,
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
            grouped_gemm (bool, optional): 推理时（no_grad）是否允许用 `torch._grouped_mm`
                把「按专家分组的 GEMM」一次算完。实测 T=256–1024 时比逐专家循环快
                1.3–2.1×；T=256 时 2.08×、T=512 1.61×、T=1024 1.26×、T≥2048 反而更慢
                （每专家的 M 已经够大，gather/scatter 抵消收益），所以只在
                `tokens <= grouped_max_tokens` 时启用。
            grouped_max_tokens (int, optional): 上面那条阈值，默认 1024。
            grouped_train (bool, optional): 训练态（`grad` 开着）是否也用 `torch._grouped_mm`。
                autograd 是支持的（注意上游梯度不能是 stride-0 的 expand 视图，正常模型路径不会），
                代价是每步要重建一次堆叠权重（不缓存，梯度要顺回原权重）。
                实测 rows（`x_flat.shape[0]`，含 HC 的多流倍数）在 256–1024 时 fwd+bwd 快
                1.2–1.6×；更大的 rows 被「每步重建堆叠权重 + gather/scatter」抵消，
                所以阈值定在 1024。整模型训练步收益很小（MoE 只占约 1/4，端到端 1.0–1.08×）。
            grouped_train_max_tokens (int, optional): 训练态走 grouped 的 rows 上限，默认 1024
                （rows=256 1.59×、512 1.21×、1024 1.41×、2048 0.97×、4096 0.96×）。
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
        self.grouped_gemm = grouped_gemm
        self.grouped_max_tokens = int(grouped_max_tokens)
        self.grouped_train = bool(grouped_train)
        self.grouped_train_max_tokens = int(grouped_train_max_tokens)
        self._stack_cache = None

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

        # int8 / int4 专家：QAT 把 gate_proj / up_proj 换成 Int8Linear / Int4Linear 后，
        # 下面的 bf16 `torch.cat` 拼权重路径会绕开量化（只读 bf16 master 权重），
        # 端到端等于没量化。这里改走一次量化 GEMM 同时算 gate/up（激活只量化一次）。
        try:
            from codon.qat import (Int8Linear, Int4Linear, fused_gate_up,
                                   fused_gate_up_int4, int8_pair_enabled,
                                   int4_pair_enabled)
        except Exception:                            # pragma: no cover - 理论上不会发生
            Int8Linear = None                        # type: ignore[assignment]
        rows = x.numel() // x.shape[-1]
        if (Int8Linear is not None
                and isinstance(gate_proj, Int8Linear) and isinstance(up_proj, Int8Linear)
                and int8_pair_enabled(gate_proj, up_proj, rows=rows)):
            gate, up = fused_gate_up(gate_proj, up_proj, x)
            return expert.down_proj(expert.act(gate) * up)
        if (Int4Linear is not None
                and isinstance(gate_proj, Int4Linear) and isinstance(up_proj, Int4Linear)
                and int4_pair_enabled(gate_proj, up_proj, rows=rows)):
            gate, up = fused_gate_up_int4(gate_proj, up_proj, x)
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

    def _expert_weight_stacks(self, keep_graph: bool = False):
        '''
        把专家权重堆成 `torch._grouped_mm` 需要的 `[E, K, N]` 布局。

        Args:
            keep_graph: 训练用。为 True 时不进 `no_grad`、也不做 `.contiguous()` 拷贝 ——
                直接把 `[E, 2H, D].transpose(1, 2)` 的转置视图交给 grouping kernel
                （实测 kernel 接受 `(E, 1, D)` 这类步长），梯度就能顺着
                `cat/stack/transpose` 回到原权重；代价是每步重建一次（实测 ~1–2 ms，
                随专家数与 hidden 线性增长），因此不缓存。为 False（推理）时走缓存：
                权重 `_version` 变了才重建，并拷贝成 contiguous。

        Returns:
            Optional[Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]]:
                `(gu, dn, gu_b, dn_b)`；不满足条件（非 gated、专家层不是普通
                `nn.Linear`、或形状不齐）时返回 `None`，调用方回退逐专家循环。

        Notes:
            缓存键是每个权重的 `(id, _version)`：`load_state_dict` / `copy_` 会推进
            `_version`，`.to(dtype)` 与 QAT 替换（Int8Linear）会换对象（id 变），
            两种失效都能覆盖，不需要额外的钩子。
        '''
        if not self.grouped_gemm or not self.use_gate or not _HAS_GROUPED_MM:
            return None
        if len(self.experts) == 0:
            return None

        keys = []
        for expert in self.experts:
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                proj = getattr(expert, name, None)
                if not isinstance(proj, nn.Linear):
                    return None                      # int8 / LoRA 等替换过的层不适用
                keys.append(id(proj.weight))
                keys.append(proj.weight._version)

        if not keep_graph:
            cache = self._stack_cache
            if cache is not None and cache['key'] == tuple(keys):
                return cache['stacks']

        has_bias = all(
            e.gate_proj.bias is not None and e.up_proj.bias is not None
            and e.down_proj.bias is not None
            for e in self.experts
        )
        with (torch.enable_grad() if keep_graph else torch.no_grad()):
            gu = torch.stack([
                torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0) for e in self.experts
            ])                                       # [E, 2H, D]
            dn = torch.stack([e.down_proj.weight for e in self.experts])   # [E, D, H]
            if has_bias:
                gu_b = torch.stack([
                    torch.cat([e.gate_proj.bias, e.up_proj.bias], dim=0) for e in self.experts
                ])                                   # [E, 2H]
                dn_b = torch.stack([e.down_proj.bias for e in self.experts])  # [E, D]
            else:
                gu_b = None
                dn_b = None

        if keep_graph:
            # 训练：不切段、不拷贝，交给 kernel 读转置视图，梯度顺着 op 链回权重
            return (gu.transpose(1, 2), dn.transpose(1, 2), gu_b, dn_b)

        stacks = (gu.transpose(1, 2).contiguous(), dn.transpose(1, 2).contiguous(), gu_b, dn_b)
        self._stack_cache = {'key': tuple(keys), 'stacks': stacks}
        return stacks

    def _routed_forward_grouped(self, x_flat: torch.Tensor, pair_token: torch.Tensor,
                                pair_expert: torch.Tensor, pair_w: torch.Tensor,
                                counts: torch.Tensor, stacks) -> torch.Tensor:
        '''
        用一次 `torch._grouped_mm` 算完所有专家的路由前向（推理与训练共用）。

        与 `_routed_forward` 的区别：不再按专家切 Python 循环，而是把排好序的
        `[P, Dim]` 一次性交给 cutlass 的分组 GEMM；`offs` 用 device 上的
        `counts.cumsum(0)`（int32），**没有 `.tolist()`**，因此没有 D2H 同步。
        训练态也走这里：`torch._grouped_mm` 自带 autograd（前提是上游梯度不是
        stride-0 的 expand 视图 —— 直接对输出 `.sum()` 再反传会命中这个限制）。

        Args:
            x_flat (torch.Tensor): [T, Dim]。
            pair_token (torch.Tensor): [P]，每个 (token, 专家) 对的 token 下标。
            pair_expert (torch.Tensor): [P]，每个 pair 的**专家号**（`flat_indices[order]`，
                不是 token 下标——用错会触发 device-side gather 越界断言）。
            pair_w (torch.Tensor): [P, 1]，该 pair 的路由权重。
            counts (torch.Tensor): [E]，每个专家分配到的 pair 数。
            stacks: `_expert_weight_stacks()` 的返回值。

        Returns:
            torch.Tensor: [T, Dim] 的路由输出（不含 shared expert）。
        '''
        gu, dn, gu_b, dn_b = stacks
        offs = counts.cumsum(0).to(torch.int32)       # 留在 device 上
        x_sorted = x_flat.index_select(0, pair_token)

        h = torch._grouped_mm(x_sorted, gu, offs=offs)
        if gu_b is not None:
            h = h + gu_b.index_select(0, pair_expert.to(torch.long))
        gate, up = h.chunk(2, dim=-1)
        act = self.experts[0].act(gate) * up

        y = torch._grouped_mm(act, dn, offs=offs)
        if dn_b is not None:
            y = y + dn_b.index_select(0, pair_expert.to(torch.long))

        out = torch.zeros_like(x_flat)
        out.index_add_(0, pair_token, (y * pair_w).to(x_flat.dtype))
        return out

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
            pair_expert = flat_indices[order]                    # [total_pairs]
            pair_weight = topk_weights.reshape(-1)[order].to(dtype).unsqueeze(-1)
            counts = torch.bincount(flat_indices, minlength=self.num_experts)

            # 中等 token 数：一次 grouped GEMM（推理 T=256–1024 快 1.3–2.1×，见 ctor）。
            grad_on = torch.is_grad_enabled()
            limit = (self.grouped_train_max_tokens if grad_on else self.grouped_max_tokens)
            stacks = None
            if (self.grouped_gemm
                    and _HAS_GROUPED_MM
                    and (not grad_on or self.grouped_train)
                    and dtype in (torch.bfloat16, torch.float16)
                    and x_flat.shape[0] <= limit):
                stacks = self._expert_weight_stacks(keep_graph=grad_on)
            if stacks is not None:
                routed_output = self._routed_forward_grouped(
                    x_flat, pair_token, pair_expert, pair_weight, counts, stacks)
            else:
                # 专家数很小，一次同步取边界比拼 8 次 .item() 便宜
                offsets = counts.cumsum(0).tolist()

                x_sorted = x_flat[pair_token]                    # [total_pairs, Dim]
                y_sorted = self._routed_forward(x_sorted, offsets)
                routed_output.index_add_(0, pair_token, y_sorted * pair_weight)

        final_output = routed_output + shared_output
        # [Batch, Seq, Dim]
        final_output = final_output.reshape(original_shape)
        return MoEOutput(output=final_output, aux_loss=aux_loss)
