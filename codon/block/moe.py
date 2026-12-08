from codon import *
from codon.block.mlp import MLP

# `torch._grouped_mm` is the only off-the-shelf op that runs a per-expert grouped GEMM in one launch;
# this machine's torch build only supports its forward pass (backward raises Invalid strides), so it is used under no_grad only.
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
            hidden_features (int, optional): intermediate dim of each expert, default `model_dim * 4`.
                Fine-grained MoE (many small experts) shrinks each expert with it: with the total parameter count fixed,
                m x more experts with 1/m the intermediate dim and m x top_k is exactly DeepSeekMoE's split.
            grouped_gemm (bool, optional): whether inference (no_grad) may use `torch._grouped_mm`
                to run the per-expert GEMM in one shot. Measured at T=256-1024 it is 1.3-2.1x faster than a per-expert loop:
                2.08x at T=256, 1.61x at T=512, 1.26x at T=1024, but slower at T>=2048
                (each expert's M is already large and gather/scatter cancels the gain), so it is enabled only when
                `tokens <= grouped_max_tokens`.
            grouped_max_tokens (int, optional): the threshold above, default 1024.
            grouped_train (bool, optional): whether the training path (grad enabled) also uses `torch._grouped_mm`.
                autograd supports it (mind that the upstream gradient must not be a stride-0 expand view, which the normal model path never is);
                the cost is rebuilding the stacked weights every step (uncached, since gradients must flow back to the original weights).
                Measured rows (`x_flat.shape[0]`, incl. HC multi-stream factors) at 256-1024 give 1.2-1.6x faster fwd+bwd;
                larger rows are cancelled by "rebuild stacked weights each step + gather/scatter",
                hence the 1024 threshold. Whole-model training gains are small (MoE is ~1/4, 1.0-1.08x end to end).
            grouped_train_max_tokens (int, optional): rows limit for the grouped training path, default 1024.
                (rows=256 1.59×,512 1.21×,1024 1.41×,2048 0.97×,4096 0.96×).
        '''
        super().__init__()
        self.model_dim = model_dim
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.use_aux_loss = use_aux_loss
        self.use_gate = use_gate
        # At inference, token counts at or below this use the fixed-shape dispatch (dense comb): static shapes, CUDA-Graph-friendly.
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

        # active count = parameters actually used by one forward: gate and shared_experts see every token
        # (counted in full), while each routed expert activates only top_k tokens. It measures compute usage, orthogonal
        # to requires_grad / lora accounting, so trainable_only/lora_only filters are deliberately ignored here.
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
        Forward for a single expert. For gated-MLP experts (`gate_proj` + `up_proj` + `down_proj`)
        the two input projections are concatenated along the output dim into one GEMM: same FLOPs, one kernel less,
        and a doubled N (shapes like 2560 -> 4096 suit the tensor core better).
        '''
        gate_proj = getattr(expert, 'gate_proj', None)
        up_proj = getattr(expert, 'up_proj', None)
        if gate_proj is None or up_proj is None:
            return expert(x)

        # int8 / int4 experts: after QAT replaces gate_proj / up_proj with Int8Linear / Int4Linear,
        # the bf16 `torch.cat` weight path below would bypass quantisation (reading bf16 master weights only),
        # making the run equivalent to no quantisation at all. Here one quantised GEMM computes gate/up (activations quantised once).
        try:
            from codon.qat import (Int8Linear, Int4Linear, fused_gate_up,
                                   fused_gate_up_int4, int8_pair_enabled,
                                   int4_pair_enabled)
        except Exception:                            # pragma: no cover - should not happen in theory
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
            return expert(x)                         # mixed bias: do not concatenate, keep semantics

        weight = torch.cat([gate_proj.weight, up_proj.weight], dim=0)
        gate, up = F.linear(x, weight, bias).chunk(2, dim=-1)
        return expert.down_proj(expert.act(gate) * up)

    def _routed_forward(self, x_sorted: torch.Tensor, offsets) -> torch.Tensor:
        '''
        Per-expert forward over tokens **already sorted by expert**.

        Args:
            x_sorted (torch.Tensor): [total_pairs, Dim]; expert e's tokens are contiguous in
                `[offsets[e-1], offsets[e])`.
            offsets (List[int]): python list of `torch.cumsum(counts)`.
        '''
        out = x_sorted.new_empty(x_sorted.shape[0], self.model_dim)
        for e, expert in enumerate(self.experts):
            start = offsets[e - 1] if e else 0
            end = offsets[e]
            if end <= start:
                continue                             # this expert has no token this round
            out[start:end] = self._expert_forward(expert, x_sorted[start:end])
        return out

    def _routed_forward_dense(self, x_flat: torch.Tensor, topk_weights: torch.Tensor,
                              topk_indices: torch.Tensor) -> torch.Tensor:
        '''
        **Fixed-shape** dispatch for small batches (decode / CUDA Graph).

        Every expert runs over all tokens (FLOPs are `num_experts` times), then the outputs are
        weighted and summed by the one-hot routing weights. In exchange, all tensor shapes depend only on
        `num_experts, tokens` - those **static** quantities - with no `argsort`, `bincount` or `offsets.tolist()` (which either have
        data-dependent shapes or force a D2H sync) - exactly what `torch.cuda.CUDAGraph` needs to capture.
        Decode is launch-bound anyway, so a few times more FLOPs is cheaper than dozens more kernels.

        Args:
            x_flat: [T, Dim], T tiny (1 when decoding).
            topk_weights: [T, K], normalised routing weights.
            topk_indices: [T, K], selected expert ids.

        Returns:
            torch.Tensor: [T, Dim] routed output (shared expert excluded).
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
        Stack expert weights into the `[E, K, N]` layout `torch._grouped_mm` needs.

        Args:
            keep_graph: training use. When True it runs outside `no_grad` and skips the `.contiguous()` copy -
                it hands the transposed view of `[E, 2H, D].transpose(1, 2)` straight to the grouping kernel
                (measured: the kernel accepts strides like `(E, 1, D)`), so gradients flow back to the original weights via
                `cat/stack/transpose`; the cost is rebuilding every step (~1-2 ms measured,
                linear in expert count and hidden size), hence no caching. False (inference) uses the cache:
                rebuild only when a weight's `_version` changes, and copy to contiguous.

        Returns:
            Optional[Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]]:
                `(gu, dn, gu_b, dn_b)`; when the conditions (gated, plain `nn.Linear` experts, matching shapes)
                do not hold it returns `None` and the caller falls back to the per-expert loop.

            The cache key is each weight's `(id, _version)`: `load_state_dict` / `copy_` advance
            `_version`, while `.to(dtype)` and QAT replacement (Int8Linear) swap objects (new id), so
            both invalidation modes are covered without extra hooks.
             both invalidation modes are covered without extra hooks.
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
                    return None                      # replaced layers (int8 / LoRA etc.) do not apply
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
            # training: no slicing, no copy; hand the transposed views to the kernel and let gradients flow back
            return (gu.transpose(1, 2), dn.transpose(1, 2), gu_b, dn_b)

        stacks = (gu.transpose(1, 2).contiguous(), dn.transpose(1, 2).contiguous(), gu_b, dn_b)
        self._stack_cache = {'key': tuple(keys), 'stacks': stacks}
        return stacks

    def _routed_forward_grouped(self, x_flat: torch.Tensor, pair_token: torch.Tensor,
                                pair_expert: torch.Tensor, pair_w: torch.Tensor,
                                counts: torch.Tensor, stacks) -> torch.Tensor:
        '''
        Compute all experts' routed forward with one `torch._grouped_mm` (inference and training share it).

        Unlike `_routed_forward`, this no longer runs a Python loop per expert but hands the sorted
        `[P, Dim]` to cutlass's grouped GEMM in one go; `offs` uses `counts.cumsum(0)`
        (int32) on device - **no `.tolist()`**, hence no D2H sync.
        Training uses it too: `torch._grouped_mm` carries autograd (given the upstream gradient is not
        a stride-0 expand view - calling `.sum()` on the output and backpropagating hits that limit).

        Args:
            x_flat (torch.Tensor): [T, Dim].
            pair_token (torch.Tensor): [P], the token index of each (token, expert) pair.
            pair_expert (torch.Tensor): [P], the **expert id** of each pair (`flat_indices[order]`,
                not the token index - mixing them up trips a device-side gather out-of-bounds assertion).
            pair_w (torch.Tensor): [P, 1], routing weight of that pair.
            counts (torch.Tensor): [E], number of pairs assigned to each expert.
            stacks: return value of `_expert_weight_stacks()`.

        Returns:
            torch.Tensor: [T, Dim] routed output (shared expert excluded).
        '''
        gu, dn, gu_b, dn_b = stacks
        offs = counts.cumsum(0).to(torch.int32)       # stays on device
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

        # Align to x's dtype so index_add_ target/source dtypes match under autocast/LoRA mixed precision
        routed_output = torch.zeros_like(x_flat, dtype=dtype)

        if not self.training and x_flat.shape[0] <= self._dense_dispatch_tokens:
            # decode: fixed-shape dispatch, CUDA-Graph-friendly (see `_routed_forward_dense`).
            routed_output = self._routed_forward_dense(x_flat, topk_weights, topk_indices)
            return MoEOutput(
                output=(routed_output + shared_output).reshape(original_shape),
                aux_loss=aux_loss,
            )

        # sorted bucketing: stably sort (token, expert) pairs by expert id so each expert's tokens
        # form one contiguous slice. Compared with "find indices per expert via torch.where" it saves num_experts
        # comparisons + nonzero (the latter also syncs), and folds the final accumulation into one index_add_.
        total_pairs = topk_indices.numel()
        if total_pairs > 0:
            flat_indices = topk_indices.reshape(-1)
            order = flat_indices.argsort(stable=True)
            pair_token = order // self.top_k                     # [total_pairs]
            pair_expert = flat_indices[order]                    # [total_pairs]
            pair_weight = topk_weights.reshape(-1)[order].to(dtype).unsqueeze(-1)
            counts = torch.bincount(flat_indices, minlength=self.num_experts)

            # Medium token counts: one grouped GEMM (inference 1.3-2.1x faster at T=256-1024, see ctor).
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
                # Few experts: one sync to fetch the boundaries is cheaper than comparing 8 .item() calls
                offsets = counts.cumsum(0).tolist()

                x_sorted = x_flat[pair_token]                    # [total_pairs, Dim]
                y_sorted = self._routed_forward(x_sorted, offsets)
                routed_output.index_add_(0, pair_token, y_sorted * pair_weight)

        final_output = routed_output + shared_output
        # [Batch, Seq, Dim]
        final_output = final_output.reshape(original_shape)
        return MoEOutput(output=final_output, aux_loss=aux_loss)
