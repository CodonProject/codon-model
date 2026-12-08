from codon import *
from codon.block.mlp import MLP
from codon.block.moe import *
import copy


class ParallelExpert(nn.Module):
    '''
    Stack a group of routed experts' weights into dense tensors and compute them with one batched GEMM.

    Compared with the per-expert Python loop in `codon/block/moe.py::MoE`, same math but 2-3x higher
    GPU utilisation (measurements in `docs/block/moe_memory.md`). Weight layout:
        weight1 [E, in, inter], inter = 2*hidden (use_gate) or hidden
        weight2 [E, hidden, out]
    With `use_gate=True`, the first half of weight1 is gate_proj and the second half up_proj (consistent with
    `MLP.forward`'s gate branch: `down(act(gate(x)) * up(x))`).

    Attributes:
        use_gate (bool): whether to use a gated MLP (SwiGLU style).
        num_experts (int): number of experts.
        weight1 (nn.Parameter): [E, in_features, inter_dim].
        bias1 (Optional[nn.Parameter]): [E, inter_dim].
        weight2 (nn.Parameter): [E, hidden_features, out_features].
        bias2 (Optional[nn.Parameter]): [E, out_features].
        act (nn.Module): activation (copied from the source experts for numerical identity).
        dropout (nn.Dropout): dropout (same as the plain `MLP` branch, applied after act).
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
        Initialise the stacked expert weights.

        Args:
            num_experts (int): number of experts.
            in_features (int): input dimension.
            hidden_features (int): intermediate dim of each expert.
            out_features (int): output dimension.
            use_gate (bool): whether to use a gated MLP.
            bias (bool): whether the linear layers carry a bias.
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
        '''Initialise each expert with `nn.Linear`'s default policy (Kaiming uniform).'''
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
        Compute all experts in parallel.

        Args:
            x (torch.Tensor): [E, capacity, in_features]; row e is expert e's input.

        Returns:
            torch.Tensor: [E, capacity, out_features].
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
    Memory/speed-friendly implementation of fine-grained (many-expert) MoE.

    Mathematically equivalent to `codon/block/moe.py::MoE` (weights migrate via `ParallelMoE.from_moe(moe)`),
    but replaces "per-expert loop + E times `torch.where`" with "one argsort -> pack -> a single batched GEMM
    -> scatter back with `index_add_`", and offers three memory switches:

    - `capacity_factor=None` (default): dropless, sizing the buffer by each expert's real max token count in the batch,
      dropping no tokens; a float (e.g. 1.25) truncates to `T*top_k/E*factor`, dropping tokens beyond capacity.
    - `chunk_size`: splits tokens into chunks and runs experts chunk by chunk, lowering the peak "expert FFN activation"
      from `T*top_k` to `chunk_size*top_k` (routing still computed once).
    - `recompute`: wraps each chunk's expert compute in activation checkpointing, recomputing the forward
      on backward and trading ~30% time for those activations (Megatron's `--recompute-modules moe_act` idea).

    Attributes:
        model_dim (int): model dimension.
        top_k (int): experts routed per token.
        num_experts (int): number of routed experts.
        hidden_features (int): intermediate dim of each expert (no longer hard-coded `model_dim * 4`).
        capacity_factor (Optional[float]): None = dropless; float = capacity truncation.
        chunk_size (Optional[int]): token chunk size for the expert compute; None = no chunking.
        recompute (bool): whether to activation-checkpoint the expert compute.
        gate (nn.Linear): routing network.
        parallel_experts (ParallelExpert): parallel experts with stacked weights.
        shared_experts (Optional[nn.ModuleList]): shared experts (every token passes through).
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
        Initialise ParallelMoE.

        Args:
            model_dim (int): model dimension.
            top_k (int): experts routed per token.
            num_experts (int): number of routed experts.
            num_shared_experts (int): number of shared experts.
            use_aux_loss (bool): whether to compute the load-balancing aux loss in training.
            use_gate (bool): whether experts use a gated MLP.
            hidden_features (int, optional): intermediate dim of each expert, default `model_dim * 4`.
            capacity_factor (float, optional): None means dropless; otherwise capacity truncation.
            chunk_size (int, optional): chunk size of the expert compute.
            recompute (bool): whether to activation-checkpoint the expert compute.
            bias (bool): whether the expert linear layers carry a bias.
            dropout (float): expert dropout.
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
        Migrate weights from an equivalent `MoE` (the per-expert loop implementation) to move existing checkpoints to the parallel one.

        Args:
            moe (MoE): source MoE module (`codon/block/moe.py`).
            **kwargs: overrides for the remaining `ParallelMoE.__init__` parameters
                      (commonly `capacity_factor`, `chunk_size`, `recompute`).

        Returns:
            ParallelMoE: the parallel implementation, mathematically equivalent to `moe` (dropout / activation copied too).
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
                    # MLP gated branch: down(act(gate_proj(x)) * up_proj(x))
                    pe.weight1[i].copy_(torch.cat([expert.gate_proj.weight, expert.up_proj.weight], dim=0).T)
                    pe.weight2[i].copy_(expert.down_proj.weight.T)
                    if pe.bias1 is not None:
                        pe.bias1[i].copy_(torch.cat([expert.gate_proj.bias, expert.up_proj.bias], dim=0))
                        pe.bias2[i].copy_(expert.down_proj.bias)
                else:
                    # MLP plain branch: fc2(dropout(act(fc1(x))))
                    pe.weight1[i].copy_(expert.fc1.weight.T)
                    pe.weight2[i].copy_(expert.fc2.weight.T)
                    if pe.bias1 is not None:
                        pe.bias1[i].copy_(expert.fc1.bias)
                        pe.bias2[i].copy_(expert.fc2.bias)

            if moe.gate.weight.dim() == 2:
                model.gate.load_state_dict(moe.gate.state_dict())
            if model.shared_experts is not None:
                model.shared_experts.load_state_dict(moe.shared_experts.state_dict())

        # activation / dropout are copied straight so experts stay bit-identical to the source
        pe.act = copy.deepcopy(expert0.act)
        pe.dropout = copy.deepcopy(expert0.dropout)
        return model

    def count_params(self, trainable_only: bool = False, active_only: bool = False, **kwargs) -> Union[int, str]:
        '''Count parameters; with `active_only=True` routed experts are scaled by `top_k`.'''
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
        '''Total / active parameters.'''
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
        Dropless packing + parallel expert compute + scatter-back for one chunk of (token, expert) pairs.

        Args:
            x_flat (torch.Tensor): [T, dim], all tokens.
            flat_indices (torch.Tensor): [P], expert id routed for each pair.
            flat_tokens (torch.Tensor): [P], global index of the token each pair belongs to.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: `(pair_outputs, original_indices)`,
            `pair_outputs` is the [P', dim] unweighted expert output and `original_indices` their
            local pair indices (P' < P under capacity truncation).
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
            # Give the buffer gradient history so `torch.utils.checkpoint` treats the input as requiring grad and really recomputes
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
        Forward: routing -> (chunked) parallel experts -> weighted scatter-back -> plus shared experts.

        Args:
            x (torch.Tensor): [Batch, Seq, Dim].

        Returns:
            MoEOutput: output plus optional aux loss.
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
