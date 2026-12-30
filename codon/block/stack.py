'''Generic sequential stack of layers with signature-aware calling.'''
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union
import torch
import torch.nn as nn
from codon.base import BasicModel

import inspect

from codon.model.cache import ModelCache, build_layer_cache, ensure_cache_entry


_STANDARD_NAMES = (
    'attention_mask',
    'output_attentions',
    'position_emb',
    'embedding_start',
    'embedding_pos',
)
_RESERVED_LAYER_KWARGS = frozenset(('hidden_states', 'past_key_value', 'past_key_values'))


@dataclass
class StackOutput:
    '''
    Output of :class:`Stack`.

    Attributes:
        output (torch.Tensor): Final hidden states (after ``final_norm`` when present).
        aux_loss (torch.Tensor, optional): Sum of the layers' ``aux_loss`` values. Defaults to
            None when no layer returned one.
        attention_weights (list, optional): Collected layer attention weights when
            ``output_attentions=True``; None otherwise.
        hidden_states (list, optional): ``[input, layer_1_out, ...]`` (before ``final_norm``)
            when ``output_hidden_states=True``; None otherwise.
        past_key_values (ModelCache, optional): The model-level cache used by this call
            (the same object passed in), or None when caching was disabled.
        residual_state (Any, optional): State of the last stateful layer, if any.
    '''
    output: torch.Tensor
    aux_loss: Optional[torch.Tensor] = None
    attention_weights: Optional[List[Any]] = None
    hidden_states: Optional[List[torch.Tensor]] = None
    past_key_values: Optional[ModelCache] = None
    residual_state: Optional[Any] = None


@dataclass(frozen=True)
class _LayerPlan:
    hidden_keyword: bool
    var_kw: bool
    named: frozenset
    cache_arg: Optional[str]
    stateful: bool


def _plan_layer(layer: nn.Module, index: int) -> _LayerPlan:
    '''Inspect one layer's ``forward`` signature once and record how Stack calls it.'''
    try:
        sig = inspect.signature(layer.forward)
    except (TypeError, ValueError) as e:
        raise TypeError(
            f'Stack layer {index} ({type(layer).__name__}): cannot inspect the forward signature: {e}'
        ) from e

    named = set()
    positional = []
    var_kw = False
    for name, param in sig.parameters.items():
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            named.add(name)
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            positional.append(name)
        elif param.kind is param.VAR_KEYWORD:
            var_kw = True

    hidden_keyword = 'hidden_states' in named or (var_kw and not positional)
    cache_arg = None
    if 'past_key_value' in named:
        cache_arg = 'past_key_value'
    elif 'past_key_values' in named:
        cache_arg = 'past_key_values'
    elif var_kw:
        cache_arg = 'past_key_value'

    # Required parameters that Stack cannot fill must fail at construction, not at the first
    # forward pass. The first positional parameter is the hidden-state input; positional-only
    # parameters can never be filled by keyword, so only the first one is reachable.
    provided = set(_STANDARD_NAMES) | {'hidden_states'}
    if cache_arg is not None:
        provided.add(cache_arg)
    hidden_first = positional[0] if (not hidden_keyword and positional) else None
    missing = []
    for name, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if param.default is not inspect.Parameter.empty:
            continue
        if name == hidden_first:
            continue
        if param.kind is param.POSITIONAL_ONLY or name not in provided:
            missing.append(name)
    if missing:
        names = ', '.join(repr(name) for name in missing)
        raise TypeError(
            f'Stack layer {index} ({type(layer).__name__}) has required forward parameter(s) '
            f'{names} that Stack does not provide; give them defaults or wrap the layer.'
        )

    return _LayerPlan(
        hidden_keyword=hidden_keyword,
        var_kw=var_kw,
        named=frozenset(named),
        cache_arg=cache_arg,
        stateful=bool(getattr(layer, '_stateful_residual', False)),
    )


class Stack(BasicModel):
    '''
    A sequential stack of arbitrary ``nn.Module`` layers.

    Feed each layer's tensor output to the next layer. Layers are called according to
    what their ``forward`` accepts and returns, which makes one class work for bare
    tensors, typed output objects and stateful residuals alike::

        stack = Stack([EncoderLayer(model_dim=256, num_heads=4) for _ in range(6)],
                      final_norm=nn.RMSNorm(256))
        out = stack(x, attention_mask=mask)
        print(out.output.shape)

        layers = Stack([EncoderLayer(model_dim=256, num_heads=4),
                        HybridDecoder(model_dim=256),
                        nn.Linear(256, 10)])
        caches = layers.alloc_cache()
        out = layers(x, past_key_values=caches)
        print(layers.describe())

    A layer is called with ``hidden_states`` as a keyword when its signature accepts that
    name (or only ``**kwargs``); otherwise the input is passed as the first positional
    argument. Standard Stack arguments (``attention_mask``, ``output_attentions``,
    ``position_emb``, ``embedding_start``, ``embedding_pos``) are forwarded only to layers
    that declare them (or accept ``**kwargs``). Extra keyword arguments of :meth:`forward`
    are validated against the union of accepting layers, then forwarded only to the layers
    that can use them. ``layer_kwargs={index: {...}}`` targets one layer and may not
    override the reserved names ``hidden_states``, ``past_key_value``, ``past_key_values``.

    Layer output protocol:
        * A bare ``torch.Tensor``, or an object with a tensor ``.output`` attribute.
        * Optional ``.aux_loss`` (summed across layers), ``.attention_weights`` (collected
          when ``output_attentions=True``), ``.past_key_value`` / ``.past_key_values`` and
          ``.residual_state``.
        * Tuple outputs are not unpacked.

    Stateful layers set ``_stateful_residual = True`` (true for built-in stateful
    topologies). A layer's ``.residual_state`` is passed as the next layer's input only to
    a stateful layer; a non-None state followed by a stateless layer raises instead of
    silently dropping it. This matches the Transformer encoder's stateful path.

    Args:
        layers (Sequence[nn.Module]): Layers applied in order. Must be non-empty.
        final_norm (nn.Module, optional): Module applied after the last layer and excluded
            from ``hidden_states``, matching :class:`TransformerEncoder`. Defaults to None.
        gradient_checkpointing (bool, optional): Checkpoint layers that support the
            ``gradient_checkpointing`` attribute (their own ``forward`` keeps its signature).
            Defaults to False.
    '''
    def __init__(
        self,
        layers: Sequence[nn.Module],
        *,
        final_norm: Optional[nn.Module] = None,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if isinstance(layers, nn.Module):
            raise TypeError(
                'Stack expects a sequence of layers (for example a list), not a single module.'
            )
        try:
            layers = list(layers)
        except TypeError as e:
            raise TypeError(f'Stack expects a sequence of nn.Module layers, got {type(layers).__name__}.') from e
        if not layers:
            raise ValueError('Stack needs at least one layer.')
        for index, layer in enumerate(layers):
            if not isinstance(layer, nn.Module):
                raise TypeError(
                    f'Stack layer {index} must be an nn.Module, got {type(layer).__name__}.'
                )
        if final_norm is not None and not isinstance(final_norm, nn.Module):
            raise TypeError(f'`final_norm` must be an nn.Module or None, got {type(final_norm).__name__}.')

        self.layers = nn.ModuleList(layers)
        self.final_norm = final_norm
        self._checkpoint_layers = frozenset()
        self._plans = tuple(_plan_layer(layer, index) for index, layer in enumerate(layers))
        if gradient_checkpointing:
            self.set_checkpoint(True)

    @classmethod
    def from_factory(cls, factory, depth, *, share_weights=False, checkpoint_layers=(), **kwargs):
        """Build layers by index. Sharing reuses the entire module, including buffers."""
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        layers = [factory(0)] * depth if share_weights else [factory(i) for i in range(depth)]
        return cls(layers, **kwargs).checkpoint_layers(checkpoint_layers)

    def checkpoint_layers(self, indices):
        """Checkpoint selected layer calls during training, including native torch modules."""
        chosen = frozenset(indices)
        if any(type(i) is not int or not 0 <= i < len(self) for i in chosen):
            raise IndexError("checkpoint layer index out of range")
        self._checkpoint_layers = chosen
        return self

    def replace_layer(self, index, layer):
        """Refresh the call signature together with the module, even for shared stacks."""
        if not isinstance(layer, nn.Module):
            raise TypeError("layer must be an nn.Module")
        plans = list(self._plans)
        plans[index] = _plan_layer(layer, index)
        if not self.training:
            layer.eval()
        self.layers[index] = layer
        self._plans = tuple(plans)
        return self

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, index):
        return self.layers[index]

    def __iter__(self):
        return iter(self.layers)

    def alloc_cache(self, *, static_capacity=None) -> ModelCache:
        '''
        Build a ready-to-use :class:`ModelCache` for this Stack.

        Each layer's own ``alloc_cache()`` is used when present, otherwise a cache is
        built for its ``attn`` module with :func:`codon.model.cache.build_cache`. Layer
        entries are keyed by their integer index; layers that do not support caching
        are omitted. Set static_capacity for fixed-window KV decode only.
        '''
        caches = ModelCache()
        for index, (layer, plan) in enumerate(zip(self.layers, self._plans)):
            if plan.cache_arg is None:
                continue
            try:
                entry = build_layer_cache(layer)
            except Exception as e:
                raise RuntimeError(
                    f'Stack layer {index} ({type(layer).__name__}) failed to allocate a cache: {e}'
                ) from e
            if entry is not None:
                caches[index] = entry
        if static_capacity is not None:
            if type(static_capacity) is not int or static_capacity < 1:
                raise ValueError("static_capacity must be a positive integer")
            if not len(caches) or not all(hasattr(c, "enable_static_window") for c in caches.values()):
                raise ValueError("All cached layers must support static KV windows")
            for entry in caches.values():
                entry.enable_static_window(static_capacity)
        return caches

    def describe(self) -> List[dict]:
        '''Summarize how each layer is called; useful for debugging heterogeneous stacks.'''
        return [
            {
                'index': index,
                'layer': type(layer).__name__,
                'accepts': sorted(plan.named) + (['*'] if plan.var_kw else []),
                'hidden_states': 'keyword' if plan.hidden_keyword else 'positional',
                'cache_arg': plan.cache_arg,
                'stateful': plan.stateful,
            }
            for index, (layer, plan) in enumerate(zip(self.layers, self._plans))
        ]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        position_emb: Optional[nn.Module] = None,
        embedding_start: Union[int, torch.Tensor] = 0,
        embedding_pos: Optional[torch.Tensor] = None,
        past_key_values: Optional[ModelCache] = None,
        past_key_value: Optional[Any] = None,
        layer_kwargs: Optional[Dict[int, dict]] = None,
        **extra_kwargs,
    ) -> StackOutput:
        '''
        Run all layers in order.

        Args:
            hidden_states (torch.Tensor): Input tensor.
            attention_mask (torch.Tensor, optional): Forwarded to layers that accept it. Defaults to None.
            output_attentions (bool, optional): Collect layer attention weights. Defaults to False.
            output_hidden_states (bool, optional): Return the input and every layer output.
                Defaults to False.
            position_emb (nn.Module, optional): Positional embedding module. Defaults to None.
            embedding_start (int or torch.Tensor, optional): Starting position. Defaults to 0.
            embedding_pos (torch.Tensor, optional): Explicit positions. Defaults to None.
            past_key_values (ModelCache, optional): Model-level cache. It may be empty or
                partially filled; missing layer entries are created in place and the same
                object is returned in ``StackOutput.past_key_values``. A legacy list/tuple
                with exactly one entry per layer is also accepted. Defaults to None (no
                caching).
            past_key_value (Any, optional): Singular alias accepted only by a one-layer Stack
                for callers written against a single DecoderLayer. Defaults to None.
            layer_kwargs (dict, optional): Per-layer keyword overrides keyed by layer index.
                Defaults to None.
            **extra_kwargs: Extra arguments forwarded to layers that accept them. Every name
                must be accepted by at least one layer.

        Returns:
            StackOutput: Tensor output plus optional loss, attention weights, hidden states,
            caches and residual state.
        '''
        if not torch.is_tensor(hidden_states):
            raise TypeError(f'Stack expects hidden_states to be a torch.Tensor, got {type(hidden_states).__name__}.')

        n = len(self.layers)
        if past_key_value is not None:
            if past_key_values is not None:
                raise ValueError('Pass either `past_key_values` or `past_key_value`, not both.')
            if n != 1:
                raise ValueError(
                    f'`past_key_value` (singular) is only accepted by a one-layer Stack; this Stack has '
                    f'{n} layers, pass `past_key_values=stack.alloc_cache()` instead.'
                )
            past_key_values = [past_key_value]
        if past_key_values is not None:
            if isinstance(past_key_values, ModelCache):
                cache = past_key_values
                invalid = [
                    key for key in cache.keys()
                    if not isinstance(key, int) or isinstance(key, bool) or not 0 <= key < n
                ]
                if invalid:
                    raise ValueError(
                        f'`past_key_values` is a ModelCache for this Stack; expected integer keys in '
                        f'[0, {n}), got {invalid!r}.'
                    )
            else:
                try:
                    count = len(past_key_values)
                except TypeError as e:
                    raise TypeError(
                        '`past_key_values` must be a ModelCache or a sized sequence with one entry '
                        'per layer (list or tuple).'
                    ) from e
                if count != n:
                    raise ValueError(
                        f'`past_key_values` must have one entry per layer: expected {n}, got {count}.'
                    )
                cache = ModelCache()
                for index, entry in enumerate(past_key_values):
                    if entry is not None:
                        cache[index] = entry
        else:
            cache = None
        if layer_kwargs is not None:
            for index in layer_kwargs:
                if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < n:
                    raise ValueError(f'`layer_kwargs` keys must be layer indices in [0, {n}), got {index!r}.')
        for name in extra_kwargs:
            if not any(plan.var_kw or name in plan.named for plan in self._plans):
                raise TypeError(f'Stack: no layer accepts extra argument {name!r}.')

        standard = {
            'attention_mask': attention_mask,
            'output_attentions': output_attentions,
            'position_emb': position_emb,
            'embedding_start': embedding_start,
            'embedding_pos': embedding_pos,
        }
        x = hidden_states
        layer_in = x
        aux_loss = None
        recompute = self.training and torch.is_grad_enabled() and bool(self._checkpoint_layers)
        if recompute and cache is not None:
            raise ValueError("Layer checkpointing cannot replay mutable caches")
        all_attentions = [] if output_attentions else None
        all_hidden_states = [x] if output_hidden_states else None
        last_state = None

        for index, (layer, plan) in enumerate(zip(self.layers, self._plans)):
            kwargs = {}
            if plan.var_kw:
                kwargs.update(standard)
            else:
                for name in _STANDARD_NAMES:
                    if name in plan.named:
                        kwargs[name] = standard[name]
            for name, value in extra_kwargs.items():
                if plan.var_kw or name in plan.named:
                    kwargs[name] = value
            cache_in = None
            if cache is not None and plan.cache_arg is not None:
                try:
                    cache_in = ensure_cache_entry(cache, index, layer)
                except Exception as e:
                    raise RuntimeError(
                        f'Stack layer {index} ({type(layer).__name__}) failed to allocate a cache: {e}'
                    ) from e
                if cache_in is not None:
                    kwargs[plan.cache_arg] = cache_in
            overrides = None if layer_kwargs is None else layer_kwargs.get(index)
            if overrides is not None:
                if not isinstance(overrides, dict):
                    raise TypeError(f'`layer_kwargs[{index}]` must be a dict, got {type(overrides).__name__}.')
                for name, value in overrides.items():
                    if name in _RESERVED_LAYER_KWARGS:
                        raise ValueError(
                            f'`layer_kwargs[{index}]` may not override {name!r}; pass it as a Stack argument instead.'
                        )
                    kwargs[name] = value

            try:
                args = () if plan.hidden_keyword else (layer_in,)
                if plan.hidden_keyword:
                    kwargs['hidden_states'] = layer_in
                if recompute and index in self._checkpoint_layers:
                    from torch.utils.checkpoint import checkpoint
                    out = checkpoint(layer, *args, use_reentrant=False, **kwargs)
                else:
                    out = layer(*args, **kwargs)
                if torch.is_tensor(out):
                    obj = None
                    x = out
                elif hasattr(out, 'output'):
                    obj = out
                    x = out.output
                else:
                    raise TypeError(
                        f'layer returned {type(out).__name__}; expected a torch.Tensor or an object '
                        'with a .output attribute'
                    )
                if not torch.is_tensor(x):
                    raise TypeError(f'layer output must be a torch.Tensor, got {type(x).__name__}')
            except Exception as e:
                raise RuntimeError(f'Stack layer {index} ({type(layer).__name__}) failed: {e}') from e

            state = getattr(obj, 'residual_state', None) if obj is not None else None
            if state is not None and index + 1 < n and not self._plans[index + 1].stateful:
                raise RuntimeError(
                    f'Stack layer {index} ({type(layer).__name__}) produced a residual_state, but the next '
                    f'layer {index + 1} ({type(self.layers[index + 1]).__name__}) is not stateful '
                    '(missing `_stateful_residual = True`); stateful layers must be consecutive.'
                )
            last_state = state
            layer_in = state if state is not None else x

            if obj is not None:
                aux = getattr(obj, 'aux_loss', None)
                if aux is not None:
                    aux_loss = aux if aux_loss is None else aux_loss + aux
            if all_attentions is not None and obj is not None:
                weights = getattr(obj, 'attention_weights', None)
                if weights is not None:
                    if isinstance(weights, (list, tuple)):
                        all_attentions.extend(weights)
                    else:
                        all_attentions.append(weights)
            if all_hidden_states is not None:
                all_hidden_states.append(x)

            returned = None
            if obj is not None:
                returned = getattr(obj, 'past_key_value', None)
                if returned is None:
                    returned = getattr(obj, 'past_key_values', None)
            if cache is not None and returned is not None and returned is not cache_in:
                cache[index] = returned

        if self.final_norm is not None:
            x = self.final_norm(x)
        return StackOutput(
            output=x,
            aux_loss=aux_loss,
            attention_weights=all_attentions,
            hidden_states=all_hidden_states,
            past_key_values=cache,
            residual_state=last_state,
        )
