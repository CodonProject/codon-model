'''Base Transformer decoder layer with config-driven building blocks and hooks.'''
from typing import Any, Dict, Optional, Union
import torch
import torch.nn as nn
from codon.base import BasicModel
from codon.utils import safecode

from codon.block.embedding import BasicEmbedding
from codon.block.norm import RMSNorm
from codon.block.attention import MultiHeadAttention, AttentionOutput
from codon.block.attention_residuals import AttnResMixer
from codon.block.hyper_connections import HyperConnection
from codon.block.moe import MoE, ParallelMoE
from codon.ops.attention_residuals import AttnResState
from codon.ops.residual_norm import fused_add_rmsnorm, fused_add_rmsnorm_eligible
from codon.model.cache import BasicLayerCache

from .config import (
    DecoderLayerConfig,
    attention_kwargs_from_legacy,
)
from .builders import (
    build_attention,
    build_ffn,
    build_norm,
    build_residual,
    build_residual_topology,
    _plain_kwargs,
)
from .outputs import FlowOutput, TransformerDecoderOutput
from .residuals import StreamResidualState


class _TransformerDecoder(BasicModel):
    '''
    Base class for Transformer Decoder layers.

    Implements a configurable decoder block with a self-attention sublayer and a
    feed-forward (flow) sublayer.  The layer can be configured either through the
    legacy keyword arguments or through a :class:`DecoderLayerConfig`, which
    selects attention / feed-forward / normalization / residual building blocks
    from the registries in :mod:`codon.block.transformer.builders`.

    Subclasses may override the hooks ``_norm``, ``_attention_block``,
    ``_attention_update``, ``_feedforward_block``, ``_residual_add`` and
    ``_forward_impl`` (or simply ``flow``) to customize a layer.

    Attributes:
        config (DecoderLayerConfig): Resolved layer configuration.
        idx (str): Layer identifier.
        model_dim (int): Model dimension.
        num_heads (int): Number of attention heads.
        num_kv_heads (int): Number of KV heads for GQA.
        attn_norm (nn.Module): Attention normalization.
        attn (nn.Module): Attention module.
        fn_norm (nn.Module): Feed-forward normalization.
        dropout (nn.Dropout): Attention output dropout.
        mlp / moe (nn.Module): Feed-forward module (``moe`` for the ``'moe'`` kind, ``mlp`` otherwise).
    '''
    def __init__(
        self,
        model_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        use_qk_norm=True,
        use_attn_gate=False,
        dropout=0.1,
        attn_type: str = 'multihead',
        attn_bias: bool=False,
        idx: Union[int, str] = None,
        attn_fuse_qkv: Union[bool, str] = False,
        use_triton: bool = False,
        ffn: Optional[Union[str, nn.Module]] = 'swiglu',
        config: Optional[DecoderLayerConfig] = None,
        attn: Optional[Union[str, nn.Module]] = None,
        attn_kwargs: Optional[dict] = None,
        ffn_kwargs: Optional[dict] = None,
        norm: str = 'pre',
        norm_type: str = 'rmsnorm',
        residual: str = 'add',
        residual_scale: float = 1.0,
        attn_dropout: bool = True,
        ffn_dropout: bool = False,
        is_causal: Optional[bool] = None,
        residual_kwargs: Optional[dict] = None,
    ):
        '''
        Initializes the Transformer Decoder layer.

        Args:
            model_dim (int, optional): Model dimension. Defaults to 1024, or is inferred
                from an attention ``hidden_size`` / feed-forward ``in_features`` when a
                module instance is passed.
            num_heads (int, optional): Number of attention heads. Defaults to 16, or is
                inferred from an attention module.
            num_kv_heads (int, optional): Number of KV heads for GQA. Defaults to 4, or is
                inferred from an attention module.
            use_qk_norm (bool, optional): Whether to apply RMSNorm to queries and keys. Defaults to True.
            use_attn_gate (bool, optional): Whether to apply gating to attention output. Defaults to False.
            dropout (float, optional): Dropout probability. Defaults to 0.1.
            attn_type (str, optional): Legacy attention type selector (``'multihead'`` / ``'mha'`` / ``'fourier'`` / ``'mhf'``).
            attn_bias (bool, optional): Whether attention projections use bias. Defaults to False.
            idx (Union[int, str], optional): Layer identifier. Defaults to None.
            attn_fuse_qkv (Union[bool, str], optional): Passed to MultiHeadAttention as ``fuse_qkv``. Defaults to False.
            use_triton (bool, optional): Enable Triton GQA kernels in the MultiHeadAttention branch.
                Defaults to False.
            ffn (Optional[str or nn.Module], optional): Feed-forward kind (``'mlp'``, ``'gated'``,
                ``'swiglu'``, ``'moe'`` or a registered name) or a ready-made ``nn.Module``.
                Defaults to ``'swiglu'``; ``None`` builds no feed-forward module (``flow`` raises
                NotImplementedError unless a subclass overrides it).
            config (Optional[DecoderLayerConfig], optional): Full layer configuration. When given it takes
                precedence over all legacy building-block arguments.
            attn (Optional[str or nn.Module], optional): Attention kind (overrides ``attn_type``)
                or a ready-made ``nn.Module``.
            attn_kwargs (Optional[dict], optional): Extra attention kwargs merged over the defaults.
            ffn_kwargs (Optional[dict], optional): Extra feed-forward kwargs.
            norm (str, optional): ``'pre'`` or ``'post'`` norm placement. Defaults to ``'pre'``.
            norm_type (str, optional): Registered normalization type. Defaults to ``'rmsnorm'``.
            residual (str, optional): Residual function name, or ``'parallel'`` for the parallel-residual
                topology. Defaults to ``'add'``.
            residual_scale (float, optional): Multiplier applied to the residual update. Defaults to 1.0.
            attn_dropout (bool, optional): Apply dropout to the attention output. Defaults to True.
            ffn_dropout (bool, optional): Apply dropout to the feed-forward output. Defaults to False.
            is_causal (Optional[bool], optional): Override the attention causality of the selected
                attention type (``True`` causal / ``False`` bidirectional). ``None`` keeps the
                attention type's default (causal for ``mha``/``multihead``). Ignored for an
                attention module instance or when ``config`` is given. Defaults to None.
            residual_kwargs (Optional[dict], optional): Keyword arguments for a stateful residual
                topology (e.g. ``{'num_streams': 4}`` for ``residual='hyper'`` or
                ``{'block_size': 2}`` for ``residual='attn_res'``). Merged over the config's
                ``residual_kwargs`` when ``config`` is given. Defaults to None.
        '''
        super().__init__()

        attn_module = None
        ffn_module = None
        if config is None:
            attn_module = attn if isinstance(attn, nn.Module) else None
            ffn_module = ffn if isinstance(ffn, nn.Module) else None
            if attn_module is not None and attn_kwargs:
                raise ValueError('Pass attention kwargs on the attn module itself, not attn_kwargs.')
            if ffn_module is not None and ffn_kwargs:
                raise ValueError('Pass feed-forward kwargs on the ffn module itself, not ffn_kwargs.')

            # Geometry inference: passing ready-made modules means the user only has
            # to hand over the modules themselves.
            if model_dim is None:
                model_dim = getattr(attn_module, 'hidden_size', None)
            if model_dim is None:
                model_dim = getattr(ffn_module, 'in_features', None)
            model_dim = 1024 if model_dim is None else model_dim
            if num_heads is None:
                num_heads = getattr(attn_module, 'num_heads', None)
            num_heads = 16 if num_heads is None else num_heads
            if num_kv_heads is None:
                num_kv_heads = getattr(attn_module, 'num_kv_heads', None)
            num_kv_heads = 4 if num_kv_heads is None else num_kv_heads

            if attn_module is not None:
                attn_name = type(attn_module).__name__.lower()
                attn_defaults = {}
            else:
                attn_name = attn if attn is not None else attn_type
                attn_defaults = attention_kwargs_from_legacy(
                    attn_name,
                    use_qk_norm=use_qk_norm,
                    use_attn_gate=use_attn_gate,
                    attn_bias=attn_bias,
                    attn_fuse_qkv=attn_fuse_qkv,
                    use_triton=use_triton,
                    dropout=dropout,
                )
            if attn_kwargs:
                attn_defaults.update(attn_kwargs)
            if is_causal is not None:
                attn_defaults['is_causal'] = bool(is_causal)
            if ffn_module is not None:
                ffn_name = 'moe' if isinstance(ffn_module, (MoE, ParallelMoE)) else 'mlp'
            else:
                ffn_name = ffn
            config = DecoderLayerConfig(
                model_dim=model_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                dropout=dropout,
                attn=attn_name,
                attn_kwargs=attn_defaults,
                ffn=ffn_name,
                ffn_kwargs=dict(ffn_kwargs or {}),
                norm=norm,
                norm_type=norm_type,
                residual=residual,
                residual_kwargs=dict(residual_kwargs or {}),
                residual_scale=residual_scale,
                attn_dropout=attn_dropout,
                ffn_dropout=ffn_dropout,
                idx=idx,
            )
        elif isinstance(attn, nn.Module) or isinstance(ffn, nn.Module):
            raise ValueError('Pass attn/ffn modules via attn=/ffn= instead of combining them with config.')
        else:
            # Config path: explicit constructor overrides take precedence over
            # the config's own ``attn_kwargs['is_causal']`` and ``idx``. An
            # encoder config carries causality as a top-level field.
            current_kwargs = _plain_kwargs(config.attn_kwargs) if config.attn_kwargs is not None else {}
            effective_kwargs = dict(current_kwargs)
            if is_causal is not None:
                effective_kwargs['is_causal'] = bool(is_causal)
            elif 'is_causal' not in effective_kwargs:
                cfg_causal = getattr(config, 'is_causal', None)
                if cfg_causal is not None:
                    effective_kwargs['is_causal'] = bool(cfg_causal)
            effective_idx = idx if idx is not None else getattr(config, 'idx', None)
            current_residual_kwargs = (
                _plain_kwargs(config.residual_kwargs)
                if config.residual_kwargs is not None else {}
            )
            effective_residual_kwargs = dict(current_residual_kwargs)
            if residual_kwargs is not None:
                effective_residual_kwargs.update(residual_kwargs)
            if (effective_kwargs != current_kwargs
                    or effective_idx != getattr(config, 'idx', None)
                    or effective_residual_kwargs != current_residual_kwargs):
                rebuilt = type(config)(**config.to_dict())
                rebuilt.attn_kwargs = effective_kwargs
                rebuilt.idx = effective_idx
                rebuilt.residual_kwargs = effective_residual_kwargs
                config = rebuilt

        self.config = config
        self.idx = str(config.idx) if config.idx is not None else safecode()
        self.model_dim = config.model_dim
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads

        # Legacy introspection attributes.
        self.attn_type = config.attn
        attn_kwargs = _plain_kwargs(config.attn_kwargs) if config.attn_kwargs is not None else {}
        self.attn_bias = bool(attn_kwargs.get('bias', False))
        self.use_qk_norm = bool(attn_kwargs.get('use_qk_norm', True))
        self.use_attn_gate = bool(attn_kwargs.get('use_gate', False))
        fuse_qkv = attn_kwargs.get('fuse_qkv', False)
        # Preserve 'auto' so MultiHeadAttention resolves it from head_dim / QAT;
        # any other value is treated as a boolean.
        self.attn_fuse_qkv = fuse_qkv if isinstance(fuse_qkv, str) else bool(fuse_qkv)

        self.norm_mode = config.norm
        self.norm_type = config.norm_type
        self.residual_mode = config.residual
        self.residual_scale = config.residual_scale
        self.attn_dropout = config.attn_dropout
        self.ffn_dropout = config.ffn_dropout

        self.attn_norm = build_norm(config.norm_type, config.model_dim)
        self.attn = attn_module if attn_module is not None else build_attention(config)
        self.fn_norm = build_norm(config.norm_type, config.model_dim)
        self.dropout = nn.Dropout(config.dropout)
        self._ffn_dropout_layer = nn.Dropout(config.dropout) if config.ffn_dropout else None

        self._ffn_attr = None
        module = ffn_module
        if module is None and config.ffn is not None:
            module = build_ffn(config)
        if module is not None:
            kind = str(config.ffn).lower() if config.ffn is not None else ''
            if kind == 'moe' or isinstance(module, (MoE, ParallelMoE)):
                self.moe = module
                self._ffn_attr = 'moe'
            else:
                self.mlp = module
                self._ffn_attr = 'mlp'

        self._residual_kwargs = (
            _plain_kwargs(config.residual_kwargs)
            if config.residual_kwargs is not None else {}
        )
        idx_value = config.idx
        if isinstance(idx_value, int):
            self._layer_index = idx_value
        elif isinstance(idx_value, str) and idx_value.lstrip('-').isdigit():
            self._layer_index = int(idx_value)
        else:
            self._layer_index = 0

        self._residual_topology = build_residual_topology(config)
        self._stateful_residual = self._residual_topology is not None
        if self._stateful_residual:
            if config.norm != 'pre':
                raise ValueError(
                    f"Residual topology {config.residual!r} only supports norm='pre'."
                )
            kind = getattr(self._residual_topology, 'kind', None)
            if kind == 'hyper':
                hc_kwargs = {
                    'num_streams': int(self._residual_kwargs.get(
                        'num_streams', getattr(self._residual_topology, 'num_streams', 4)
                    )),
                    'layer_index': 2 * self._layer_index,
                    'dynamic': bool(self._residual_kwargs.get('dynamic', True)),
                    'tanh': bool(self._residual_kwargs.get('tanh', True)),
                    'alpha_scale': float(self._residual_kwargs.get('alpha_scale', 1e-2)),
                    'beta_scale': float(self._residual_kwargs.get('beta_scale', 1e-2)),
                    'dropout': float(self._residual_kwargs.get('dropout', 0.0)),
                }
                self.hc_attn = HyperConnection(config.model_dim, **hc_kwargs)
                hc_kwargs['layer_index'] = 2 * self._layer_index + 1
                self.hc_ffn = HyperConnection(config.model_dim, **hc_kwargs)
            elif kind == 'attn_res':
                self.attn_res_attn = AttnResMixer(config.model_dim)
                self.attn_res_ffn = AttnResMixer(config.model_dim)
            else:
                raise NotImplementedError(
                    f"Residual topology {config.residual!r} is not supported by DecoderLayer. "
                    "Subclass DecoderLayer and override _forward_impl, or register a topology "
                    "whose factory returns HyperTopology/AttnResTopology."
                )
            self._residual_fn = None
        else:
            residual_name = 'add' if self.residual_mode == 'parallel' else self.residual_mode
            self._residual_fn = build_residual(residual_name, config)

    def forward(
        self,
        hidden_states: Union[torch.Tensor, Any],
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: BasicEmbedding = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[BasicLayerCache] = None,
    ) -> TransformerDecoderOutput:
        '''
        Forward pass of the Transformer Decoder layer.

        Args:
            hidden_states (torch.Tensor or ResidualState): Input hidden states ``[B, L, D]`` or the
                residual state returned by the previous layer for stateful residual topologies
                (``residual='hyper'`` / ``'attn_res'``). A tensor passed to a stateful layer
                starts a fresh residual state.
            attention_mask (torch.Tensor, optional): Attention mask. Defaults to None.
            output_attentions (bool, optional): Whether to return attention weights. Defaults to False.
            position_emb (BasicEmbedding, optional): Positional embedding module. Defaults to None.
            embedding_start (int, optional): Starting position for embedding. Defaults to 0.
            embedding_pos (torch.Tensor, optional): Explicit positions for embedding. Defaults to None.
            past_key_value (tuple[torch.Tensor, torch.Tensor], optional): Past KV cache. Defaults to None.

        Returns:
            TransformerDecoderOutput: Output object containing hidden states and other information.
        '''
        if getattr(self, '_stateful_residual', False):
            if past_key_value is not None:
                raise NotImplementedError(
                    f"Residual topology {self.residual_mode!r} does not support KV cache / "
                    "incremental decoding yet."
                )
            if (getattr(self, 'gradient_checkpointing', False)
                    and torch.is_grad_enabled()):
                raise RuntimeError(
                    f"gradient_checkpointing is not supported with stateful residual topology "
                    f"{self.residual_mode!r} yet."
                )
        if (getattr(self, 'gradient_checkpointing', False)
                and torch.is_grad_enabled() and past_key_value is None):
            return self.checkpoint(
                self._forward_impl,
                hidden_states,
                attention_mask,
                output_attentions,
                position_emb,
                embedding_start,
                embedding_pos,
                past_key_value,
            )
        return self._forward_impl(
            hidden_states,
            attention_mask,
            output_attentions,
            position_emb,
            embedding_start,
            embedding_pos,
            past_key_value,
        )

    # ------------------------------------------------------------------
    # Customization hooks: override any of these in a subclass.
    # ------------------------------------------------------------------
    def _norm(self, x: torch.Tensor, module: nn.Module) -> torch.Tensor:
        '''Apply a normalization module to ``x``.'''
        return module(x)

    def _attention_block(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: BasicEmbedding = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[BasicLayerCache] = None,
    ) -> AttentionOutput:
        '''Run the attention module and return its output.'''
        return self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            position_emb=position_emb,
            embedding_start=embedding_start,
            embedding_pos=embedding_pos,
            past_key_value=past_key_value,
        )

    def _attention_update(self, output: torch.Tensor) -> torch.Tensor:
        '''Post-process the raw attention output before the residual add.'''
        return self.dropout(output) if self.attn_dropout else output

    def _feedforward_block(self, x: torch.Tensor) -> FlowOutput:
        '''Run the feed-forward module (with optional output dropout).'''
        flow_output = self.flow(x)
        if self._ffn_dropout_layer is not None:
            flow_output = FlowOutput(
                output=self._ffn_dropout_layer(flow_output.output),
                aux_loss=flow_output.aux_loss,
            )
        return flow_output

    def _residual_add(
        self,
        residual: torch.Tensor,
        update: torch.Tensor,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        '''Combine the residual stream with a sublayer update.'''
        scale = self.residual_scale if scale is None else scale
        return self._residual_fn(residual, update, scale)

    def _residual_norm_weight(self, module: Any):
        '''Return ``(weight, eps)`` for a plain RMSNorm module, or ``None``.'''
        if isinstance(module, RMSNorm) and not module.channel_first:
            return module.gamma, module.eps
        if isinstance(module, nn.RMSNorm):
            eps = module.eps if module.eps is not None else torch.finfo(torch.float32).eps
            return module.weight, eps
        return None

    def _fused_residual_norm(self, residual: torch.Tensor, update: torch.Tensor, norm: Any):
        '''Fuse ``residual + update`` followed by a plain RMSNorm when eligible.

        Returns ``(new_residual, normalized)`` or ``None`` to use the eager path.
        Only the default add residual and stateless plain RMSNorm are fused;
        custom normalizations, stateful residuals and compiled/replay paths keep
        the eager path.
        '''
        if getattr(self, '_stateful_residual', False):
            return None
        if getattr(self, 'residual_mode', 'add') != 'add':
            return None
        if type(self)._norm is not _TransformerDecoder._norm:
            return None
        if type(self)._residual_add is not _TransformerDecoder._residual_add:
            return None
        if getattr(self, 'residual_scale', 1.0) != 1.0:
            return None
        if norm is None:
            return None
        params = self._residual_norm_weight(norm)
        if params is None:
            return None
        weight, eps = params
        if not fused_add_rmsnorm_eligible(residual, update, weight):
            return None
        return fused_add_rmsnorm(residual, update, weight, eps)

    def _forward_impl(
        self,
        hidden_states: Union[torch.Tensor, Any],
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
        position_emb: BasicEmbedding = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: torch.Tensor = None,
        past_key_value: Optional[BasicLayerCache] = None,
    ) -> TransformerDecoderOutput:
        if getattr(self, '_stateful_residual', False):
            topology = self._residual_topology
            if torch.is_tensor(hidden_states):
                state = topology.init_state(hidden_states)
            else:
                state = hidden_states
            kind = getattr(topology, 'kind', None)
            if kind == 'hyper' and not isinstance(state, StreamResidualState):
                raise TypeError(
                    "residual='hyper' expects a torch.Tensor or StreamResidualState, "
                    f"got {type(state).__name__}."
                )
            if kind == 'attn_res' and not isinstance(state, AttnResState):
                raise TypeError(
                    "residual='attn_res' expects a torch.Tensor or AttnResState, "
                    f"got {type(state).__name__}."
                )
            state = topology.begin_layer(state, self._layer_index)
            aux_box: Dict[str, Any] = {}

            def attention_step(x: torch.Tensor) -> torch.Tensor:
                attn_in = self._norm(x, self.attn_norm)
                out = self._attention_block(
                    attn_in,
                    attention_mask=attention_mask,
                    output_attentions=output_attentions,
                    position_emb=position_emb,
                    embedding_start=embedding_start,
                    embedding_pos=embedding_pos,
                    past_key_value=past_key_value,
                )
                aux_box['attention'] = out
                return self._attention_update(out.output)

            def feedforward_step(x: torch.Tensor) -> torch.Tensor:
                fn_in = self._norm(x, self.fn_norm)
                flow = self._feedforward_block(fn_in)
                aux_box['flow'] = flow
                return flow.output

            scale = self.residual_scale
            if kind == 'hyper':
                streams = state.streams

                def attn_branch(x: torch.Tensor) -> torch.Tensor:
                    update = attention_step(x)
                    return update * scale if scale != 1.0 else update

                def ffn_branch(x: torch.Tensor) -> torch.Tensor:
                    update = feedforward_step(x)
                    return update * scale if scale != 1.0 else update

                streams = self.hc_attn(streams, attn_branch)
                streams = self.hc_ffn(streams, ffn_branch)
                next_state = StreamResidualState(streams=streams)
            elif kind == 'attn_res':
                h = self.attn_res_attn.mix(state.blocks, state.partial_block)
                update = attention_step(h)
                if scale != 1.0:
                    update = update * scale
                partial = update if state.partial_block is None else state.partial_block + update
                state = AttnResState(blocks=list(state.blocks), partial_block=partial)
                h = self.attn_res_ffn.mix(state.blocks, state.partial_block)
                update = feedforward_step(h)
                if scale != 1.0:
                    update = update * scale
                partial = update if state.partial_block is None else state.partial_block + update
                next_state = AttnResState(blocks=list(state.blocks), partial_block=partial)
            else:
                raise NotImplementedError(
                    f"Residual topology {self.residual_mode!r} is not supported by DecoderLayer. "
                    "Subclass DecoderLayer and override _forward_impl."
                )

            attention_output: AttentionOutput = aux_box['attention']
            flow_output: FlowOutput = aux_box['flow']
            return TransformerDecoderOutput(
                idx=self.idx,
                output=topology.finalize(next_state),
                attention_weights=attention_output.attention_weights,
                attention_mask=attention_mask,
                aux_loss=flow_output.aux_loss,
                past_key_value=attention_output.past_key_value,
                use_emb=position_emb,
                emb_start=embedding_start,
                emb_pos=embedding_pos,
                residual_state=next_state,
            )

        if self.residual_mode == 'parallel':
            # Attention and feed-forward both read the same input; updates are summed
            # before a single residual add.
            attn_in = self._norm(hidden_states, self.attn_norm)
            fn_in = self._norm(hidden_states, self.fn_norm)
            attention_output: AttentionOutput = self._attention_block(
                attn_in,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=position_emb,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
                past_key_value=past_key_value,
            )
            flow_output = self._feedforward_block(fn_in)
            update = self._attention_update(attention_output.output) + flow_output.output
            hidden_states = self._residual_add(hidden_states, update)
            aux_loss = flow_output.aux_loss
        elif self.norm_mode == 'pre':
            attn_in = self._norm(hidden_states, self.attn_norm)
            attention_output: AttentionOutput = self._attention_block(
                attn_in,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=position_emb,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
                past_key_value=past_key_value,
            )
            update = self._attention_update(attention_output.output)
            fused = self._fused_residual_norm(hidden_states, update, self.fn_norm)
            if fused is not None:
                hidden_states, fn_in = fused
            else:
                hidden_states = self._residual_add(hidden_states, update)
                fn_in = self._norm(hidden_states, self.fn_norm)
            flow_output = self._feedforward_block(fn_in)
            hidden_states = self._residual_add(hidden_states, flow_output.output)
            aux_loss = flow_output.aux_loss
        else:
            # Post-norm: normalize after each residual add.
            attention_output: AttentionOutput = self._attention_block(
                hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                position_emb=position_emb,
                embedding_start=embedding_start,
                embedding_pos=embedding_pos,
                past_key_value=past_key_value,
            )
            update = self._attention_update(attention_output.output)
            fused = self._fused_residual_norm(hidden_states, update, self.attn_norm)
            if fused is not None:
                _, hidden_states = fused
            else:
                hidden_states = self._residual_add(hidden_states, update)
                hidden_states = self._norm(hidden_states, self.attn_norm)

            flow_output = self._feedforward_block(hidden_states)
            fused = self._fused_residual_norm(hidden_states, flow_output.output, self.fn_norm)
            if fused is not None:
                _, hidden_states = fused
            else:
                hidden_states = self._residual_add(hidden_states, flow_output.output)
                hidden_states = self._norm(hidden_states, self.fn_norm)
            aux_loss = flow_output.aux_loss

        return TransformerDecoderOutput(
            idx=self.idx,
            output=hidden_states,
            attention_weights=attention_output.attention_weights,
            attention_mask=attention_mask,
            aux_loss=aux_loss,
            past_key_value=attention_output.past_key_value,
            use_emb=position_emb,
            emb_start=embedding_start,
            emb_pos=embedding_pos
        )

    def forward_dc(
        self,
        data: TransformerDecoderOutput,
        current_layer_kv: Optional[BasicLayerCache] = None
    ) -> TransformerDecoderOutput:
        '''
        Forward pass utilizing a TransformerDecoderOutput object for chained execution.

        Args:
            data (TransformerDecoderOutput): Input data from the previous layer.
            current_layer_kv (Optional[Tuple[torch.Tensor, torch.Tensor]], optional): KV cache for the current layer. Defaults to None.

        Returns:
            TransformerDecoderOutput: Output object for the next layer.
        '''
        if getattr(self, '_stateful_residual', False):
            raise NotImplementedError(
                f"forward_dc is not supported with stateful residual topology "
                f"{self.residual_mode!r} yet."
            )
        need_attn_weight = data.attention_weights is not None
        return self.forward(
            hidden_states=data.output,
            attention_mask=data.attention_mask,
            output_attentions=need_attn_weight,
            position_emb=data.use_emb,
            embedding_start=data.emb_start,
            embedding_pos=data.emb_pos,
            past_key_value=current_layer_kv,
        )

    def flow(self, x: torch.Tensor) -> FlowOutput:
        '''
        Feed-forward (flow) computation.

        By default this calls the configured feed-forward module (``mlp``/``moe``)
        and wraps its output in a :class:`FlowOutput`. Subclasses may override this
        method to implement a custom feed-forward network.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            FlowOutput: Output from the flow layer.

        Raises:
            NotImplementedError: When the layer has no feed-forward module configured.
        '''
        module = getattr(self, self._ffn_attr, None) if self._ffn_attr is not None else None
        if module is None:
            raise NotImplementedError('No feed-forward module configured for this layer.')
        output = module(x)
        if isinstance(output, FlowOutput):
            return output
        aux_loss = getattr(output, 'aux_loss', None)
        if hasattr(output, 'output'):
            output = output.output
        return FlowOutput(output=output, aux_loss=aux_loss)


# Friendly public name for building a single configurable decoder layer:
#     layer = DecoderLayer(model_dim=256, num_heads=4, attn='mha', ffn='swiglu')
# or plug in ready-made modules:
#     layer = DecoderLayer(attn=MultiHeadAttention(256, 4), ffn=MLP.SwiGLU(256))
DecoderLayer = _TransformerDecoder
