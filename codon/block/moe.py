from dataclasses import dataclass
from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel
import copy
import math
from codon.block.mlp import MLP
from codon.distributed import all_to_all_counts, all_to_all_single

# `torch._grouped_mm` is the only off-the-shelf op that runs a per-expert grouped GEMM in one launch.
# It supports autograd; routed weights are views of one persistent stacked storage (see MoE._relink_stacked_experts).
_HAS_GROUPED_MM = hasattr(torch, '_grouped_mm')


class _StackedExpertViews(torch.autograd.Function):
    '''
    Zero-copy stacked-weight views for `torch._grouped_mm`, backed by one persistent
    `[E, 2H, D]` / `[E, D, H]` storage shared with the routed experts' leaf parameters.

    Forward hands transposed views of the storage to the grouped GEMM; backward routes each
    expert's gradient slice back to that expert's leaf parameter (`gate_proj.weight`, ...), so
    regular optimizers update the shared storage in place without rebuilding the stacks.

    `specs` has one `(output_index, expert, start, stop)` entry per leaf parameter in `params` order:
    output 0 is `gu` (transposed storage, slices `[0:H)` / `[H:2H)`), output 1 is `dn` (transposed,
    per-expert whole), output 2/3 are the gate/up and down biases (already in stacked layout).
    '''

    @staticmethod
    def forward(ctx, gu_storage, dn_storage, gu_b_storage, dn_b_storage, specs, *params):
        ctx.specs = specs
        return (
            gu_storage.transpose(1, 2),
            dn_storage.transpose(1, 2),
            gu_b_storage,
            dn_b_storage,
        )

    @staticmethod
    def backward(ctx, g_gu, g_dn, g_gub, g_dnb):
        # undo the forward transposes so every output gradient lives in storage orientation
        views = (
            g_gu.transpose(1, 2) if g_gu is not None else None,
            g_dn.transpose(1, 2) if g_dn is not None else None,
            g_gub,
            g_dnb,
        )
        grads = []
        for out_idx, expert, start, stop in ctx.specs:
            grad = views[out_idx][expert]
            if start is not None:
                grad = grad[start:stop]
            grads.append(grad)
        return (None, None, None, None, None, *grads)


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
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        use_gate: bool = False,
        dropout: float = 0.1,
        bias: bool = True,
        use_swiglu: bool = False,
    ):
        '''
        Initialize the Expert module.

        Args:
            in_features (int): Number of input features.
            hidden_features (int): Number of hidden features.
            out_features (int): Number of output features.
            use_gate (bool, optional): Whether to use Gated MLP (e.g. SwiGLU). Defaults to False.
            dropout (float, optional): Dropout probability. Defaults to 0.1.
            bias (bool, optional): Whether linear layers carry a bias. Defaults to True.
            use_swiglu (bool, optional): Use the fused gate_up_proj SwiGLU layout. Defaults to False.
        '''
        super().__init__(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            bias=bias,
            use_gate=use_gate,
            dropout=dropout,
            act_layer='swiglu' if use_swiglu else 'silu',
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
        chunk_size: Optional[int] = None,
        recompute: bool = False,
        use_swiglu: bool = False,
        bias: bool = True,
        dropout: float = 0.1,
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
                autograd supports it (mind that the upstream gradient must not be a stride-0 expand view, which the normal model path never is).
                Expert weights share one persistent stacked storage; `_StackedExpertViews` hands transposed views to the kernel
                and routes each expert's gradient slice back to its leaf parameter, so no per-step stack rebuild is needed.
                Measured rows (`x_flat.shape[0]`, incl. HC multi-stream factors) at 256/512 favor grouped fwd+bwd (1.1-1.2x),
                while rows>=1024 are roughly parity or slower through gather/scatter, hence the 1024 threshold.
                Whole-model training gains are small (MoE is ~1/4, 1.0-1.08x end to end).
            grouped_train_max_tokens (int, optional): rows limit for the grouped training path, default 1024.
                (with persistent storage, rows=256 1.23×,512 1.13×,1024 0.94×,2048 0.91×,4096 0.83×).
            chunk_size (int, optional): tokens per chunk for the routed expert compute. None = no chunking.
                Chunking bounds the routed-expert FFN activation memory to `chunk_size * top_k` pairs
                (routing is still computed once over all tokens); it also applies at inference.
            recompute (bool, optional): activation-checkpoint each chunk's expert compute during training,
                recomputing the forward on backward and trading time for expert activation memory
                (the `moe_act` style recompute from Megatron; like `ParallelMoE.recompute`).
            use_swiglu (bool, optional): use the fused `gate_up_proj` SwiGLU layout for experts. Defaults to False.
                (Per-expert fallback is used; `torch._grouped_mm` stacked paths stay on the plain/gated layouts.)
            bias (bool, optional): whether expert linear layers carry a bias. Defaults to True.
            dropout (float, optional): expert dropout probability. Defaults to 0.1.
        '''
        super().__init__()
        self.model_dim = model_dim
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.use_aux_loss = use_aux_loss
        self.use_gate = use_gate
        self.use_swiglu = bool(use_swiglu)
        self.expert_bias = bool(bias)
        self.expert_dropout = float(dropout)
        # At inference, token counts at or below this use the fixed-shape dispatch (dense comb): static shapes, CUDA-Graph-friendly.
        self._dense_dispatch_tokens = 8
        self.grouped_gemm = grouped_gemm
        self.grouped_max_tokens = int(grouped_max_tokens)
        self.grouped_train = bool(grouped_train)
        self.grouped_train_max_tokens = int(grouped_train_max_tokens)
        self.chunk_size = int(chunk_size) if chunk_size is not None else None
        self.recompute = bool(recompute)
        self._stack_cache = None

        self.hidden_features = hidden_features if hidden_features is not None else model_dim * 4
        hidden_dim = self.hidden_features

        self.experts = nn.ModuleList([
            Expert(
                model_dim, hidden_dim, model_dim,
                use_gate=use_gate, dropout=dropout, bias=bias, use_swiglu=use_swiglu,
            ) for _ in range(num_experts)
        ])

        self.shared_experts = None
        if num_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                Expert(
                    model_dim, hidden_dim, model_dim,
                    use_gate=use_gate, dropout=dropout, bias=bias, use_swiglu=use_swiglu,
                ) for _ in range(num_shared_experts)
            ])
        
        self.gate = nn.Linear(model_dim, num_experts, bias=False)

        # Persistent stacked storage shared with the per-expert leaf parameters (see `_relink_stacked_experts`).
        self._stacked_storage = None
        self._stacked_params = None
        self._stacked_specs = None
        if self.use_gate and self.grouped_gemm and _HAS_GROUPED_MM:
            self._relink_stacked_experts()

    def _collect_stacked_params(self):
        '''
        Collect the leaf parameters of the routed gated experts that persistent storage can back.

        Returns `None` when the experts are not plain gated `nn.Linear`s (e.g. after QAT replaced
        them with Int8Linear/Int4Linear, or LoRA wrapped them), mirroring the old eligibility check.

        Returns:
            Optional[Tuple[Tuple[Tensor, ...], Tuple[Tensor, ...], List[Tuple]]]:
                `(weights, biases, specs)` in a single consistent parameter order:
                per expert `[gate_w, up_w, down_w, gate_b, up_b, down_b]` (biases only when all
                experts have all three, otherwise empty as in the old grouped path).
        '''
        n_experts = len(self.experts)
        h, d = self.hidden_features, self.model_dim
        weights = []
        per_expert_biases = []
        for expert in self.experts:
            gate_proj = getattr(expert, 'gate_proj', None)
            up_proj = getattr(expert, 'up_proj', None)
            down_proj = getattr(expert, 'down_proj', None)
            if not (isinstance(gate_proj, nn.Linear) and isinstance(up_proj, nn.Linear)
                    and isinstance(down_proj, nn.Linear)):
                return None
            if (tuple(gate_proj.weight.shape) != (h, d)
                    or tuple(up_proj.weight.shape) != (h, d)
                    or tuple(down_proj.weight.shape) != (d, h)):
                return None
            weights.extend((gate_proj.weight, up_proj.weight, down_proj.weight))
            per_expert_biases.append((gate_proj.bias, up_proj.bias, down_proj.bias))

        has_bias = all(all(b is not None for b in biases) for biases in per_expert_biases)
        if has_bias:
            if any(tuple(b.shape) != (h,) for biases in per_expert_biases
                   for b in biases[:2]) or any(
                    tuple(b.shape) != (d,) for biases in per_expert_biases for b in biases[2:]):
                return None
            biases = tuple(b for biases in per_expert_biases for b in biases)
        else:
            biases = ()

        specs = []
        for e in range(n_experts):
            specs.append((0, e, 0, h))
            specs.append((0, e, h, 2 * h))
            specs.append((1, e, None, None))
        for e in range(n_experts):
            specs.append((2, e, 0, h))
            specs.append((2, e, h, 2 * h))
            specs.append((3, e, None, None))
        assert len(specs) >= len(weights) and len(specs) - len(weights) == len(biases)
        if not has_bias:
            specs = specs[:3 * n_experts]
        return tuple(weights), biases, specs

    def _drop_stacked_experts(self):
        '''Release the persistent stacked storage (the leaf parameters keep their own data alive).'''
        self._stacked_storage = None
        self._stacked_params = None
        self._stacked_specs = None
        self._stack_cache = None

    def _relink_stacked_experts(self) -> bool:
        '''
        (Re)build the shared storage and point every eligible expert leaf parameter at its slice.

        Needed at construction and after `.to()/.cuda()` (which replaces per-parameter storage).
        Returns False and drops the storage when the current experts are not plain gated Linears.
        '''
        collected = self._collect_stacked_params()
        if collected is None:
            self._drop_stacked_experts()
            return False
        weights, biases, specs = collected
        n_experts = len(self.experts)
        h, d = self.hidden_features, self.model_dim
        proto = weights[0]
        device, dtype = proto.device, proto.dtype
        with torch.no_grad():
            gu_st = torch.empty((n_experts, 2 * h, d), device=device, dtype=dtype)
            dn_st = torch.empty((n_experts, d, h), device=device, dtype=dtype)
            for e in range(n_experts):
                gate_w, up_w, down_w = weights[3 * e: 3 * e + 3]
                gu_st[e, :h].copy_(gate_w)
                gu_st[e, h:].copy_(up_w)
                dn_st[e].copy_(down_w)
            if biases:
                gu_b_st = torch.empty((n_experts, 2 * h), device=device, dtype=dtype)
                dn_b_st = torch.empty((n_experts, d), device=device, dtype=dtype)
                for e in range(n_experts):
                    gate_b, up_b, down_b = biases[3 * e: 3 * e + 3]
                    gu_b_st[e, :h].copy_(gate_b)
                    gu_b_st[e, h:].copy_(up_b)
                    dn_b_st[e].copy_(down_b)
            else:
                gu_b_st = None
                dn_b_st = None
            for e in range(n_experts):
                gate_w, up_w, down_w = weights[3 * e: 3 * e + 3]
                gate_w.data = gu_st[e, :h]
                up_w.data = gu_st[e, h:]
                down_w.data = dn_st[e]
            if biases:
                for e in range(n_experts):
                    gate_b, up_b, down_b = biases[3 * e: 3 * e + 3]
                    gate_b.data = gu_b_st[e, :h]
                    up_b.data = gu_b_st[e, h:]
                    down_b.data = dn_b_st[e]
        self._stacked_storage = (gu_st, dn_st, gu_b_st, dn_b_st)
        self._stacked_params = weights + biases
        self._stacked_specs = specs
        self._stack_cache = None
        return True

    def _apply(self, fn, recurse=True):
        module = super()._apply(fn, recurse)
        if self._stacked_params is not None:
            # `.to()`/`.cuda()` converts every parameter into a fresh tensor; rebuild the shared storage
            self._relink_stacked_experts()
        return module
    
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
            keep_graph: training use. When True it returns transposed views of the persistent shared
                storage through a small autograd Function that routes each expert's gradient slice back
                to that expert's leaf parameter; no stack/copy is rebuilt per step. False (inference)
                returns the views directly (zero copy, cached tuple), which reflect any later
                in-place weight update because they share storage with the leaf parameters.

        Returns:
            Optional[Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]]:
                `(gu, dn, gu_b, dn_b)`; when the conditions (gated, plain `nn.Linear` experts, matching shapes)
                do not hold it returns `None` and the caller falls back to the per-expert loop.
        '''
        if not self.grouped_gemm or not self.use_gate or not _HAS_GROUPED_MM:
            return None
        if len(self.experts) == 0:
            return None

        collected = self._collect_stacked_params()
        if collected is None:
            # QAT/LoRA replaced layers with non-linear modules: release any stale stacked storage
            self._drop_stacked_experts()
            return None
        weights, biases, specs = collected
        current = weights + biases
        if (self._stacked_params is None
                or len(current) != len(self._stacked_params)
                or any(c is not p for c, p in zip(current, self._stacked_params))):
            # first use (grouped path enabled after construction), or parameters were replaced
            # by e.g. `load_state_dict(assign=True)`: rebuild the shared storage once
            if not self._relink_stacked_experts():
                return None
            current = self._stacked_params
            specs = self._stacked_specs
        gu_st, dn_st, gu_b_st, dn_b_st = self._stacked_storage

        if not keep_graph:
            cache = self._stack_cache
            if cache is not None:
                return cache
            stacks = (gu_st.transpose(1, 2), dn_st.transpose(1, 2), gu_b_st, dn_b_st)
            self._stack_cache = stacks
            return stacks

        return _StackedExpertViews.apply(
            gu_st, dn_st, gu_b_st, dn_b_st, specs, *current)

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

    def _routed_weighted_forward(self, x_flat: torch.Tensor, topk_weights: torch.Tensor,
                                 topk_indices: torch.Tensor, dtype) -> torch.Tensor:
        '''
        Route-and-combine over a block of tokens: sort pairs by expert, run the expert FFN
        (grouped GEMM fast path when eligible, else the per-expert loop) and scatter the weighted
        result back. Self-contained so `forward` can call it per token chunk / inside a checkpoint.
        '''
        routed_output = torch.zeros_like(x_flat, dtype=dtype)
        total_pairs = topk_indices.numel()
        if total_pairs == 0:
            return routed_output

        # sorted bucketing: stably sort (token, expert) pairs by expert id so each expert's tokens
        # form one contiguous slice. Compared with "find indices per expert via torch.where" it saves num_experts
        # comparisons + nonzero (the latter also syncs), and folds the final accumulation into one index_add_.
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
        return routed_output

    def _routed_forward_chunked(self, x_flat: torch.Tensor, topk_weights: torch.Tensor,
                                topk_indices: torch.Tensor, dtype) -> torch.Tensor:
        '''
        Apply `_routed_weighted_forward` to token chunks, bounding expert-activation memory to
        `chunk_size * top_k` pairs. With `recompute` in training, each chunk is activation-checkpointed
        (forward recomputed on backward) instead of storing its expert FFN intermediates.
        '''
        num_tokens = x_flat.shape[0]
        checkpoint_on = self.recompute and self.training and torch.is_grad_enabled()
        if checkpoint_on and not x_flat.requires_grad:
            # checkpoint only recomputes when at least one tensor input requires grad; give the input
            # gradient history through a zero contribution so it does, even if the caller's x does not.
            anchor = next((p for p in self.parameters() if p.requires_grad), None)
            if anchor is not None:
                x_flat = x_flat + (anchor.sum() * 0).to(dtype)

        chunk = self.chunk_size if self.chunk_size is not None else num_tokens
        chunk = max(int(chunk), 1)
        outs = []
        for start in range(0, num_tokens, chunk):
            end = min(start + chunk, num_tokens)

            def run(x_in, w_chunk=topk_weights[start:end], i_chunk=topk_indices[start:end]):
                return self._routed_weighted_forward(x_in, w_chunk, i_chunk, dtype)

            if checkpoint_on:
                out = torch.utils.checkpoint.checkpoint(run, x_flat[start:end], use_reentrant=False)
            else:
                out = run(x_flat[start:end])
            outs.append(out)
        return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]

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

        if not self.training and x_flat.shape[0] <= self._dense_dispatch_tokens:
            # decode: fixed-shape dispatch, CUDA-Graph-friendly (see `_routed_forward_dense`).
            routed_output = self._routed_forward_dense(x_flat, topk_weights, topk_indices)
            return MoEOutput(
                output=(routed_output + shared_output).reshape(original_shape),
                aux_loss=aux_loss,
            )

        if self.chunk_size is not None or (self.recompute and self.training):
            routed_output = self._routed_forward_chunked(x_flat, topk_weights, topk_indices, dtype)
        else:
            routed_output = self._routed_weighted_forward(x_flat, topk_weights, topk_indices, dtype)

        final_output = routed_output + shared_output
        # [Batch, Seq, Dim]
        final_output = final_output.reshape(original_shape)
        return MoEOutput(output=final_output, aux_loss=aux_loss)


class ParallelExpert(nn.Module):
    '''
    Stack a group of routed experts' weights into dense tensors and compute them with one batched GEMM.

    Compared with the per-expert Python loop in `MoE`, same math but 2-3x higher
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

    Mathematically equivalent to `MoE` (weights migrate via `ParallelMoE.from_moe(moe)`),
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
        ep_group=None,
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
            ep_group (optional): torch.distributed process group for expert
                parallelism.  When given, routed experts are partitioned across
                the ranks in the group (contiguous, possibly uneven) and tokens
                are exchanged with all-to-all.  `None` keeps every expert local.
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
        self.ep_group = ep_group
        if ep_group is None:
            self.ep_size = 1
            self.ep_rank = 0
            self.ep_start = 0
            self.num_local_experts = num_experts
        else:
            import torch.distributed as dist
            if not (dist.is_available() and dist.is_initialized()):
                raise ValueError('ep_group requires an initialized torch.distributed process group')
            if chunk_size is not None:
                raise ValueError(
                    'chunk_size is not supported together with expert parallelism; '
                    'omit chunk_size when ep_group is set'
                )
            self.ep_size = dist.get_world_size(ep_group)
            self.ep_rank = dist.get_rank(ep_group)
            if num_experts < self.ep_size:
                raise ValueError(
                    f'num_experts ({num_experts}) must be >= expert parallel size ({self.ep_size})'
                )
            base, rem = divmod(num_experts, self.ep_size)
            self.num_local_experts = base + (1 if self.ep_rank < rem else 0)
            self.ep_start = self.ep_rank * base + min(self.ep_rank, rem)

        self.gate = nn.Linear(model_dim, num_experts, bias=False)
        self.parallel_experts = ParallelExpert(
            self.num_local_experts,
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
            moe (MoE): source MoE module.
            **kwargs: overrides for the remaining `ParallelMoE.__init__` parameters
                      (commonly `capacity_factor`, `chunk_size`, `recompute`).

        Returns:
            ParallelMoE: the parallel implementation, mathematically equivalent to `moe` (dropout / activation copied too).
        '''
        expert0 = moe.experts[0]
        if getattr(moe, 'use_swiglu', False):
            raise NotImplementedError(
                'ParallelMoE does not support use_swiglu experts yet; '
                'use MoE without ep_group or a gated/plain expert layout.'
            )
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
            start = model.ep_start
            for local_i in range(model.num_local_experts):
                expert = moe.experts[start + local_i]
                if moe.use_gate:
                    # MLP gated branch: down(act(gate_proj(x)) * up_proj(x))
                    pe.weight1[local_i].copy_(torch.cat([expert.gate_proj.weight, expert.up_proj.weight], dim=0).T)
                    pe.weight2[local_i].copy_(expert.down_proj.weight.T)
                    if pe.bias1 is not None:
                        pe.bias1[local_i].copy_(torch.cat([expert.gate_proj.bias, expert.up_proj.bias], dim=0))
                        pe.bias2[local_i].copy_(expert.down_proj.bias)
                else:
                    # MLP plain branch: fc2(dropout(act(fc1(x))))
                    pe.weight1[local_i].copy_(expert.fc1.weight.T)
                    pe.weight2[local_i].copy_(expert.fc2.weight.T)
                    if pe.bias1 is not None:
                        pe.bias1[local_i].copy_(expert.fc1.bias)
                        pe.bias2[local_i].copy_(expert.fc2.bias)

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
        total += routed // self.num_local_experts * self.top_k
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

    def _local_expert_forward(
        self,
        x: torch.Tensor,
        local_ids: torch.Tensor,
        capacity: Optional[int] = None,
    ) -> torch.Tensor:
        '''
        Run the received (token, local-expert) pairs through this rank's experts.

        Args:
            x (torch.Tensor): [R, dim] received hidden states.
            local_ids (torch.Tensor): [R], local expert id per received row.
            capacity (int, optional): fixed per-expert capacity (for capacity_factor
                truncation); when None the local maximum count is used.

        Returns:
            torch.Tensor: [R, dim] expert outputs in the same order as `x`;
            rows dropped by capacity truncation are zero.
        '''
        num_rows = x.shape[0]
        if num_rows == 0:
            return x.new_zeros((0, self.model_dim))
        num_local = self.num_local_experts

        order = torch.argsort(local_ids, stable=True)
        sorted_ids = local_ids[order]
        counts = torch.bincount(sorted_ids, minlength=num_local)
        offsets = (counts.cumsum(0) - counts).to(sorted_ids.device)
        positions = torch.arange(num_rows, device=x.device) - offsets[sorted_ids]

        if capacity is None:
            capacity = int(counts.max().item())
            kept_order = order
            kept_ids = sorted_ids
            kept_pos = positions
        else:
            keep = positions < capacity
            kept_order = order[keep]
            kept_ids = sorted_ids[keep]
            kept_pos = positions[keep]

        buffer = x.new_zeros(num_local, capacity, self.model_dim)
        if self.recompute and self.training:
            buffer = buffer + self.parallel_experts.weight1.sum() * 0.0
        if kept_order.numel() > 0:
            buffer[kept_ids, kept_pos] = x.index_select(0, kept_order)

        def _run(buffer: torch.Tensor) -> torch.Tensor:
            out = self.parallel_experts(buffer)
            return out[kept_ids, kept_pos]

        if self.recompute and self.training:
            kept_out = torch.utils.checkpoint.checkpoint(_run, buffer, use_reentrant=False)
        else:
            kept_out = _run(buffer)
        result = x.new_zeros(num_rows, self.model_dim)
        if kept_order.numel() > 0:
            result = result.index_copy(0, kept_order, kept_out)
        return result

    def _forward_expert_parallel(
        self,
        x_flat: torch.Tensor,
        flat_indices: torch.Tensor,
        flat_tokens: torch.Tensor,
        flat_weights: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        '''Token dispatch -> local expert compute -> token combine.'''
        import torch.distributed as dist

        device = x_flat.device
        world = self.ep_size
        base, rem = divmod(self.num_experts, world)

        # Global expert id -> (owner rank, local expert id).  Ranks before `rem`
        # own one extra expert; `ends` holds exclusive upper bounds per rank.
        experts = torch.arange(self.num_experts, device=device)
        ends = torch.tensor(
            [(r + 1) * base + min(r + 1, rem) for r in range(world)],
            device=device,
            dtype=torch.long,
        )
        owners = torch.searchsorted(ends, experts, right=True)
        owner = owners[flat_indices]
        local_ids = flat_indices - (owner * base + owner.clamp(max=rem))

        # Group pairs by destination rank; within a destination, pair order is
        # preserved (stable sort), which keeps per-expert token order and
        # capacity truncation identical to a non-EP run over concatenated ranks.
        order = torch.argsort(owner, stable=True)
        send_owner = owner[order]
        send_tokens = flat_tokens[order]
        send_local_ids = local_ids[order]
        send_counts = torch.bincount(send_owner, minlength=world)
        recv_counts = all_to_all_counts(send_counts, group=self.ep_group)
        send_splits = send_counts.tolist()
        recv_splits = recv_counts.tolist()

        send_hidden = x_flat.index_select(0, send_tokens)
        recv_hidden = all_to_all_single(
            send_hidden, send_splits, recv_splits, group=self.ep_group
        )
        recv_local_ids = torch.empty(
            sum(recv_splits), dtype=torch.long, device=device
        )
        dist.all_to_all_single(
            recv_local_ids,
            send_local_ids.contiguous(),
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.ep_group,
        )

        capacity = None
        if self.capacity_factor is not None:
            total_pairs = torch.tensor(
                [num_tokens * self.top_k], dtype=torch.long, device=device
            )
            dist.all_reduce(total_pairs, op=dist.ReduceOp.SUM, group=self.ep_group)
            capacity = max(int(total_pairs.item() / self.num_experts * self.capacity_factor), 4)

        recv_out = self._local_expert_forward(recv_hidden, recv_local_ids, capacity=capacity)
        back = all_to_all_single(
            recv_out, recv_splits, send_splits, group=self.ep_group
        )
        pair_out = back.new_zeros((order.numel(), self.model_dim))
        pair_out = pair_out.index_copy(0, order, back)

        routed_output = torch.zeros(
            num_tokens, self.model_dim, dtype=torch.float32, device=device
        )
        routed_output.index_add_(
            0,
            flat_tokens,
            pair_out.float() * flat_weights.unsqueeze(-1),
        )
        return routed_output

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

        if self.ep_size > 1:
            routed_output = self._forward_expert_parallel(
                x_flat, flat_indices, flat_tokens, flat_weights, num_tokens
            )
        else:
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
