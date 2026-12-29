from dataclasses import dataclass
from typing import Any, List, Optional, Union
import torch
import torch.nn as nn
from codon.base import BasicModel

import warnings

from codon.block.attention import KimiDeltaAttention, MultiHeadAttention
from codon.block.hyper_connections import HyperConnectionBlock, HyperConnectionOutput
from codon.qat import QATPolicy, apply_qat_by_name, qat_summary
from codon.block.ffn import DenseFFN, MoEFFN
from codon.model.cache import ModelCache, build_layer_cache, ensure_cache_entry
from codon.ops import ValueResidualState
from codon.ops.hyper_connections import expand_streams, reduce_streams


@dataclass
class BlockOutput:
    '''
    Output of a block / stack.

    Args:
        output (torch.Tensor): hyper hidden matrix [n, B, L, d] (the stack exit has already reduced it to [B, L, d]).
        aux_loss (torch.Tensor, optional): sum of the load-balancing losses of all MoE sub-layers; non-None during training.
        attention_weights (List[torch.Tensor], optional): attention weights of every sub-layer.
        past_key_values: per-sub-layer cache list on a block, or the shared ``ModelCache``
            on ``HyperStack``.
    '''
    output: torch.Tensor
    aux_loss: Optional[torch.Tensor] = None
    attention_weights: Optional[List[torch.Tensor]] = None
    past_key_values: Optional[Any] = None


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
    ep_group=None,
) -> BasicModel:
    '''`kind` is 'moe' or 'dense'.'''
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
        ep_group=ep_group,
    )


class Cell(BasicModel):
    '''
    Skeleton of one decoder sub-layer: `attn_norm -> attn -> (+residual)`, `ffn_norm -> ffn -> (+residual)`.

    `HyperConnectionBlock` requires the inner module to expose `attn_norm / attn / ffn_norm / ffn / dropout`;
    this class provides exactly those five attributes. `attn` is a `KimiDeltaAttention` / `MultiHeadAttention` directly,
    so `build_cache(cell.attn)` stays fully compatible with the existing cache logic.

    It also provides a plain residual `forward` without HC, for "with / without HC" comparisons.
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
        '''Plain Pre-Norm residual (no HC), used for comparisons only.'''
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

    Concretely:

    * the first `num_kda` sub-layers (default 3) use `KimiDeltaAttention` (KDA) and the last one uses `MultiHeadAttention`
      (GQA:`num_kv_heads < num_heads`);
    * every sub-layer gets one `HyperConnectionBlock` per residual slot, with `layer_index` numbered consecutively from `layer_offset`,
      so Eq.14's `a_m = e_{k mod num_streams}` rotates across residual streams (the 8 connection points of one block never read the same stream twice);
    * value residual is attached to the GQA sub-layer only: KDA's value geometry (`head_k_dim × expand_v`) differs from GQA's (`kv_heads × head_dim`),
      so the two must not share a family, which would force cross-family projection.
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
        moe_ep_group=None,
        gqa_ffn: str = 'moe',
        value_residual: str = 'learnable',
        value_residual_lambda: float = 2.0,
        value_residual_init: float = 0.5,
        dynamic: bool = True,
        dropout: float = 0.1,
        bias: bool = False,
        layer_offset: int = 0,
        qat: str = 'none',
        qat_bits: int = 8,
    ):
        '''
        Args:
            dim: model dimension d (width of each hyper hidden row).
            num_heads: number of attention heads.
            num_kv_heads: number of GQA KV heads.
            num_streams: HC expansion rate n (number of residual streams).
            num_kda: number of KDA sub-layers in the block (the 3 of `3 kimi + 1 gqa`).
            kda_head_k_dim: KDA head_k dim; `None` derives it from `dim // num_heads`.
            kda_expand_v: KDA value expansion factor.
            kda_compile_op: wrap KDA's in-chunk kernel with torch.compile (forward+backward, usable in training).
                Measured here on one sub-layer fwd+bwd: L=512 13.2->6.2 ms, L=2048 29.4->15.8 ms.
            kda_compile_op_mode: torch.compile mode for the operator (default 'default').
            kda_compile_train: wrap the whole KDA layer forward (incl. backward) in training -
                this fuses conv/norm/gating on top of the operator; measured on one sub-layer fwd+bwd
                L=512 15.4->5.3 ms, L=2048 35.9->14.0 ms. When enabled together with `kda_compile_op`
                the whole-layer compilation takes precedence.
            kda_compile_train_mode: mode of the whole-layer training compilation (default 'default').
            compile_train: in training, wrap **each sub-layer** (`HyperConnectionBlock`: attn + ffn + residual mixing)
                in its own torch.compile layer; eval/inference stays eager. This covers MoE and HC too, unlike KDA-only compilation;
                measured on one block fwd+bwd: L=512 123.8->50.4 ms (2.45x), L=2048 168.1->89.2 ms (1.89x).
                When enabled, `kda_compile_train` is turned off automatically (to avoid nested compilation).
            compile_train_mode: mode of the sub-layer compilation (default 'default').
            moe_top_k / moe_num_experts / moe_num_shared_experts / moe_use_aux_loss / moe_use_gate: MoE FFN configuration.
            moe_hidden_features: intermediate dim of each expert; `None` uses `MoE`'s default `dim * 4`.
                For fine-grained small experts set it to `dim // m` while scaling `moe_num_experts` by `m` and `moe_top_k` by `m`,
                which keeps the active parameter count unchanged while total parameters grow by `m`.
            moe_parallel_threshold: once the expert count reaches it, the FFN switches to `ParallelMoE` (padded bmm);
                `None` always uses the per-expert-loop `MoE`. For fine-grained experts (E>=32) keep the default 32;
                with `qat != 'none'` `MoE` is forced (`ParallelMoE`'s stacked parameters cannot be replaced by int8).
            moe_ep_group: optional ``torch.distributed`` group for expert parallelism; forwarded to
                :class:`MoEFFN` / :class:`ParallelMoE`. Requires an initialized process group.
            gqa_ffn: which FFN the GQA sub-layer uses - 'moe' or 'dense' (Coda uses the latter).
            value_residual: value-residual mode of the GQA sub-layer ('none' / 'identity' / 'constant' / 'learnable').
            value_residual_lambda / value_residual_init: initial values for the constant / learnable modes.
            dynamic: whether HC uses the dynamic version (DHC, paper Eq.10-13).
            dropout: dropout inside the sub-layers.
            bias: whether attention projections carry a bias.
            layer_offset: `layer_index` of this block's first HC connection, keeping Eq.14's rotation continuous across blocks.
            qat: QAT scope - `'none'` (default, all bf16), `'ffn'` (quantise FFN projections only),
                `'all'` (FFN + attention projections). Router, norms and HC/value-residual parameters always stay bf16.
            qat_bits: weight bit width - `8` -> `Int8Linear` (W8A8, default), `4` -> `Int4Linear`
                (W4A8: 4-bit weights, 8-bit activations; memory is 1/4 of bf16, see `docs/qat/int4.md` for the error).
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
            ep_group=moe_ep_group,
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
        self.qat_bits = int(qat_bits)
        if qat != 'none':
            self.apply_qat()

    def enable_compile_train(self, mode: str = 'default') -> int:
        '''
        Wrap each sub-layer (`HyperConnectionBlock.forward`, i.e. attn + ffn + residual mixing as a whole) in its own
        `torch.compile(..., dynamic=False)`, effective in training only.

        Difference from `torch.compile(whole model)`: the unit is smaller, each graph covers 1 sub-layer, peak memory is lower and
        a failing sub-layer only affects itself; the price is losing cross-sub-layer constant folding, so the gain is a bit smaller
        (one block fwd+bwd: whole-model style ~3x, sub-layer style 2.45x).

        The implementation swaps `layer.forward` for a closure (module structure unchanged, so `state_dict` keys stay the same);
        compilation happens lazily on the first forward, one graph per input shape. If compiled execution raises, that sub-layer
        permanently falls back to eager without affecting the others.

        Args:
            mode: torch.compile mode ('default' / 'reduce-overhead' / 'max-autotune').

        Returns:
            int: number of sub-layers newly compiled by this call (repeated calls do not re-wrap).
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
        Replace this block's `nn.Linear` with quantised layers according to the policy (in place, safe to call repeatedly).

        `qat='ffn'`: quantise only each sub-layer's FFN (expert `fc1`/`fc2`, dense `gate_up_proj`/`down_proj`);
        `qat='attn'`: quantise attention projections only (KDA q/k/v/o, GQA q/k/v/o);
        `qat='ffn+attn'`: both;
        `qat='all'`: every linear layer except router/norm/HC/value-residual.
        Every mode skips the MoE router (`gate`), norms, HC mixing parameters and the value-residual gate.

        The bit width comes from `qat_bits`: 8 -> `Int8Linear` (W8A8), 4 -> `Int4Linear` (W4A8).

        Returns:
            int: number of layers replaced.
        '''
        if policy is None:
            bits = int(getattr(self, 'qat_bits', 8))
            if self.qat == 'ffn':
                policy = QATPolicy.ffn(bits=bits)
            elif self.qat == 'attn':
                policy = QATPolicy.attention(bits=bits)
            elif self.qat in ('ffn+attn', 'attn+ffn'):
                policy = QATPolicy.ffn_and_attention(bits=bits)
            elif self.qat == 'all':
                policy = QATPolicy.full(bits=bits)
            else:
                raise ValueError(f"unknown qat mode: {self.qat!r}")
        return apply_qat_by_name(self, policy=policy)

    def qat_summary(self) -> dict:
        '''Quantisation coverage (layer count / parameter share / first few layer paths).'''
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
            hidden_states: hyper hidden matrix [n, B, L, d].
            past_key_values: list of `num_sublayers` caches (in sub-layer order); None means no cache.

        Returns:
            BlockOutput: `output` is still [n, B, L, d].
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
    Experimental stack `Prelude + Body x (num_blocks - 2) + Coda`, handling the three things outside a block:

    1. `expand_streams` at the entrance and `reduce_streams` at the exit (paper §2.1: replicate n times in, sum rows out);
    2. a fresh `ValueResidualState` every forward, shared along the whole stack - the Prelude's GQA is the first
       layer of its family to execute, so it writes V_1 and the Body / Coda GQAs read it to mix.
       **The state's lifetime must be a single forward**: V_1 is the first layer's value for "every position of this segment";
       during prefill it has L dims and during token-by-token decode only 1, the two aligning position by position,
       so a new state is needed on every decode step (calling `forward()` through `generate()` satisfies that naturally).
       Reusing one state across decode steps freezes V_1 at the first step and disagrees with prefill;
    3. managing caches in sub-layer order: `alloc_cache()` returns one `ModelCache` keyed by
       `(block_index, sublayer_index)`, and token-by-token decode reuses that same cache.

    On caches and gradients: this repo's `KVLayerCache.update` / `GatedDeltaAttentionLayerCache.update`
    `detach()` on write, i.e. they are inference-only; a forward that passes a cache cannot backprop into k/v (or the delta-rule state).
    Hence `use_cache` defaults to False - do not pass a cache in training; at inference call `alloc_cache()` explicitly and
    pass the result as `past_key_values=`.

    The cache follows the model-level convention used by `Stack` and the language models:
    pass a `ModelCache` (empty or partially filled) and it is filled in place and returned;
    `None` disables caching. Legacy nested block lists are accepted and converted, and
    `use_cache=True` auto-allocation without a passed cache remains for compatibility but is
    deprecated.

    `qat` (quantisation-aware training): `'none'` all bf16; `'ffn'` quantise FFN projections only (recommended);
    `'all'` adds attention projections. Router / norm / HC / value-residual always stay bf16.
    The bit width is chosen by `qat_bits`: 8 -> W8A8 (`Int8Linear`), 4 -> W4A8 (`Int4Linear`).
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
        qat_bits: int = 8,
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
            qat_bits=qat_bits,
        )
        common.update(block_kwargs)

        sublayers = num_kda + 1
        blocks = [Prelude(layer_offset=0, **common)]
        for i in range(1, num_blocks - 1):
            blocks.append(Body(layer_offset=i * sublayers, **common))
        blocks.append(Coda(layer_offset=(num_blocks - 1) * sublayers, **common))

        self.blocks = nn.ModuleList(blocks)
        self.dim = dim

    def alloc_cache(self) -> ModelCache:
        '''Build a `ModelCache` with one entry per sub-layer, keyed by `(block, sublayer)`.'''
        cache = ModelCache()
        for block_index, block in enumerate(self.blocks):
            for sublayer_index, layer in enumerate(block.layers):
                try:
                    entry = build_layer_cache(layer)
                except Exception as e:
                    raise RuntimeError(
                        f'HyperStack block {block_index} sub-layer {sublayer_index} '
                        f'({type(layer).__name__}) failed to allocate a cache: {e}'
                    ) from e
                if entry is not None:
                    cache[(block_index, sublayer_index)] = entry
        return cache

    def qat_summary(self) -> dict:
        '''int8 coverage of the whole stack (layer count / parameter share / first few layer paths).'''
        return qat_summary(self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: Any = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_values: Optional[ModelCache] = None,
        value_residual_state: Optional[ValueResidualState] = None,
    ) -> BlockOutput:
        '''
        Args:
            hidden_states: [B, L, d].
            past_key_values: a `ModelCache` keyed by `(block_index, sublayer_index)`; it may be
                             empty or partially filled and is filled in place. A legacy nested
                             list in `alloc_cache()`'s old shape is also accepted and converted.
                             When None and `use_cache=True`, a cache is allocated internally for
                             compatibility (deprecated; prefer passing `stack.alloc_cache()`).

        Returns:
            BlockOutput: `output` is [B, L, d] (already reduced).
        '''
        streams = expand_streams(hidden_states, self.num_streams)

        if value_residual_state is None and self.value_residual != 'none':
            value_residual_state = ValueResidualState()

        if past_key_values is not None and not isinstance(past_key_values, ModelCache):
            if not isinstance(past_key_values, (list, tuple)):
                raise TypeError(
                    '`past_key_values` must be a ModelCache or a legacy nested list of per-block '
                    f'cache lists, got {type(past_key_values).__name__}.'
                )
            if len(past_key_values) != len(self.blocks):
                raise ValueError(
                    f'expected {len(self.blocks)} per-block cache lists, got {len(past_key_values)}'
                )
            converted = ModelCache()
            for block_index, block_caches in enumerate(past_key_values):
                if len(block_caches) != len(self.blocks[block_index].layers):
                    raise ValueError(
                        f'block {block_index}: expected {len(self.blocks[block_index].layers)} '
                        f'sublayer caches, got {len(block_caches)}'
                    )
                for sublayer_index, entry in enumerate(block_caches):
                    if entry is not None:
                        converted[(block_index, sublayer_index)] = entry
            past_key_values = converted

        if past_key_values is not None:
            expected = {
                (block_index, sublayer_index)
                for block_index, block in enumerate(self.blocks)
                for sublayer_index in range(len(block.layers))
            }
            invalid = [key for key in past_key_values.keys() if key not in expected]
            if invalid:
                raise ValueError(
                    '`past_key_values` contains keys that do not belong to this HyperStack: '
                    f'{invalid!r}; expected (block_index, sublayer_index) pairs.'
                )

        if past_key_values is None and self.use_cache:
            warnings.warn(
                'HyperStack(use_cache=True) auto-allocating a cache inside forward is deprecated; '
                'pass past_key_values=stack.alloc_cache() instead.',
                DeprecationWarning,
                stacklevel=2,
            )
            past_key_values = self.alloc_cache()

        aux_loss = None
        weights = [] if output_attentions else None
        for i, block in enumerate(self.blocks):
            block_past = None
            if past_key_values is not None:
                block_past = []
                for j, layer in enumerate(block.layers):
                    try:
                        entry = ensure_cache_entry(past_key_values, (i, j), layer)
                    except Exception as e:
                        raise RuntimeError(
                            f'HyperStack block {i} sub-layer {j} ({type(layer).__name__}) '
                            f'failed to allocate a cache: {e}'
                        ) from e
                    block_past.append(entry)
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
            if past_key_values is not None and out.past_key_values is not None:
                for j, entry in enumerate(out.past_key_values):
                    if entry is not None:
                        past_key_values[(i, j)] = entry

        return BlockOutput(
            output=reduce_streams(streams),
            aux_loss=aux_loss,
            attention_weights=weights,
            past_key_values=past_key_values,
        )
