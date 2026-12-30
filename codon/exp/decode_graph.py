'''
CUDA Graph wrapper for the decode (token-by-token) forward pass.

Why it is needed: at L=1 an eager KDA sublayer takes ~1.56 ms, while the actual FLOPs are only a few microseconds
-- over 93% is kernel launch / python dispatch. Measured: capturing the same sublayer as a CUDA Graph
brings it to 0.10 ms per step (**15.5x**).

Preconditions for entering a graph (all required):

1. **Fixed-shape caches**: the KDA/GDN recurrent state (`state` + `conv_state`) is a fixed-size tensor to begin with;
   the GQA/KV cache must first be cut into a fixed window with `KVLayerCache.enable_static_window()`
   (`k/v` then return views of the whole capacity, with invalid positions masked by an additive mask);
2. **No D2H sync and no data-dependent shapes inside the forward**: the MoE decode path now uses fixed-shape dispatch
   (`MoE._routed_forward_single`, no `argsort`/`bincount`/`.tolist()`);
3. **Inference only**: weights are frozen during capture; training should stay eager.

Usage::

    caches = model.alloc_cache()
    graph = DecodeGraph(model, caches)
    graph.prefill(prompt_hidden_states)              # eager, normal prefill
    for pos in range(prompt_len, prompt_len + n):
        ref = model(hidden_states=x_t, past_key_values=caches, embedding_start=pos)  # do not do this
        out = graph.step(x_t, start_pos=pos)                                        # use this instead
'''
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch


def _tensor_slots(cache: Any):
    '''List the tensor slots of a cache object that can be directly cloned/copy_'d (including list/tuple elements).'''
    slots = []
    for name, value in vars(cache).items():
        if isinstance(value, torch.Tensor):
            slots.append((cache, name, None, value))
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    slots.append((cache, name, i, item))
    return slots


def _iter_caches(caches) -> Iterator[Any]:
    '''Iterate the per-layer cache objects of a ``ModelCache`` or a nested cache list.'''
    layer_caches = getattr(caches, 'layer_caches', None)
    if layer_caches is not None:
        yield from layer_caches.values()
        return
    for block in caches:
        if isinstance(block, (list, tuple)):
            yield from block
        else:
            yield block


def _snapshot(caches) -> List[Tuple[Any, str, Optional[int], torch.Tensor]]:
    snap = []
    for cache in _iter_caches(caches):
        for owner, name, idx, tensor in _tensor_slots(cache):
            snap.append((owner, name, idx, tensor.detach().clone()))
    return snap


def _restore(snap) -> None:
    for owner, name, idx, saved in snap:
        current = getattr(owner, name)
        target = current if idx is None else current[idx]
        if target.shape == saved.shape:
            target.copy_(saved)


class DecodeGraph:
    '''
    Single-token forward graph that is lazily captured per `(start position, input shape)`.

    Args:
        model: a model with a KV cache (`HyperStack` etc.); its signature must accept
            `hidden_states` / `past_key_values` / `embedding_start`.
        caches: the `ModelCache` returned by `model.alloc_cache()` (a legacy nested cache
            list is also accepted); `KVLayerCache` needs `enable_static_window()` first.
        warmup: number of warm-up runs before capture (lets the allocator prepare its blocks).

    Notes:
        The warm-up runs before capture advance the cache state, so building the graph snapshots the cache and
        restores it in place with `copy_` afterwards (keeping the tensor identities, because the graph references the same buffers).
    '''

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        caches=None,
        warmup: int = 2,
        share_pool: bool = False,
        forward_fn: Optional[Callable[[torch.Tensor, int], Any]] = None,
        max_graphs: Optional[int] = None,
    ):
        if caches is None:
            raise ValueError('DecodeGraph requires the KV caches to capture')
        if forward_fn is None and model is None:
            raise ValueError('DecodeGraph requires either a model or a forward_fn')
        self.model = model
        self.caches = caches
        self.forward_fn = forward_fn
        self.warmup = max(1, int(warmup))
        self.max_graphs = None if max_graphs is None else max(1, int(max_graphs))
        self._graphs: Dict[Tuple[int, Tuple[int, ...]], torch.cuda.CUDAGraph] = {}
        self._inputs: Dict[Tuple[int, Tuple[int, ...]], torch.Tensor] = {}
        self._outputs: Dict[Tuple[int, Tuple[int, ...]], Any] = {}
        # One graph per position; with a shared pool every graph reuses the same memory, so memory does not grow linearly with the number of graphs.
        self._pool = torch.cuda.graph_pool_handle() if share_pool else None
        self._prepare_static_buffers()

    def _prepare_static_buffers(self) -> None:
        '''Build lazy buffers such as the static mask before capture (allocations inside the graph go to the graph pool).'''
        for cache in _iter_caches(self.caches):
            if getattr(cache, 'is_static', False):
                mask_fn = getattr(cache, 'attention_mask', None)
                if mask_fn is not None and int(getattr(cache, 'capacity', 0)) > 0:
                    mask_fn()

    # ---- cache position ----
    def _set_position(self, start_pos: int) -> None:
        for cache in _iter_caches(self.caches):
            setter = getattr(cache, 'set_length', None)
            if setter is not None:
                setter(start_pos)

    def _run(self, x: torch.Tensor, start_pos: int):
        if self.forward_fn is not None:
            return self.forward_fn(x, start_pos)
        return self.model(
            hidden_states=x,
            past_key_values=self.caches,
            embedding_start=start_pos,
        )

    # ---- graph construction ----
    @torch.no_grad()
    def _capture(self, key, hidden_states: torch.Tensor, start_pos: int) -> None:
        self._set_position(start_pos)
        x = hidden_states.detach().clone().contiguous()
        snap = _snapshot(self.caches)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(self.warmup):
                # Reuse the target slot even when it is the last free position.
                self._set_position(start_pos)
                self._run(x, start_pos)
        torch.cuda.current_stream().wait_stream(stream)

        # Warm-up advanced the cache; graph construction must start from the target state, otherwise the graph reads the
        # after-warm-up state (and the hard-coded write offsets would be wrong too).
        self._set_position(start_pos)
        _restore(snap)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            out = self._run(x, start_pos)

        # Construction runs the forward once for real, and the new tensors it writes become new attributes of the cache; roll them back so
        # that replay recomputes from the target state (the graph references the same buffer addresses).
        _restore(snap)
        self._set_position(start_pos)
        graph.replay()

        self._graphs[key] = graph
        self._inputs[key] = x
        self._outputs[key] = out

    # ---- public API ----
    @torch.no_grad()
    def step(self, hidden_states: torch.Tensor, start_pos: int):
        '''Run one decode step (captures the graph on first encounter of this position), returning this step's output.'''
        key = (int(start_pos), tuple(hidden_states.shape))
        self._set_position(start_pos)
        if (
            self.max_graphs is not None
            and key not in self._graphs
            and len(self._graphs) >= self.max_graphs
        ):
            # Bounded-graph mode: stop capturing after max_graphs positions and fall back to eager.
            return self._run(hidden_states, start_pos)
        if key not in self._graphs:
            self._capture(key, hidden_states, start_pos)
        x = self._inputs[key]
        if x.data_ptr() != hidden_states.data_ptr():
            x.copy_(hidden_states)
        self._graphs[key].replay()
        return self._outputs[key]

    def __len__(self) -> int:
        return len(self._graphs)


def enable_static_kv_windows(caches, capacity: int) -> bool:
    '''Switch every layer cache to a static KV window of ``capacity`` tokens.

    Returns False (leaving the caches untouched) when a cache does not support
    fixed-shape windows, e.g. recurrent / growing-state caches. Callers must
    fall back to eager decoding in that case.
    '''
    layers = list(_iter_caches(caches))
    if not layers:
        return False
    for cache in layers:
        if not hasattr(cache, 'enable_static_window'):
            return False
    for cache in layers:
        cache.enable_static_window(capacity)
    return True


def build_decode_graph_for_model(
    model: torch.nn.Module,
    caches,
    capacity: int,
    *,
    warmup: int = 2,
    share_pool: bool = False,
    max_graphs: Optional[int] = None,
    forward_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[DecodeGraph]:
    '''Build a ``DecodeGraph`` for a token-id ``CausalLanguageModel`` if possible.

    Returns None when CUDA is unavailable or the caches do not support static KV
    windows; the caller should then use the regular eager decode path.
    '''
    if not torch.cuda.is_available():
        return None
    cache_list = list(_iter_caches(caches))
    if not cache_list:
        return None
    if any(not hasattr(cache, 'enable_static_window') for cache in cache_list):
        return None
    for cache in cache_list:
        cache.enable_static_window(capacity)
    extra = dict(forward_kwargs or {})
    cache_ref = caches

    def _forward(input_ids: torch.Tensor, start_pos: int):
        return model.forward(
            input_ids=input_ids,
            start_pos=start_pos,
            past_key_values=cache_ref,
            **extra,
        )

    return DecodeGraph(
        model=model,
        caches=caches,
        warmup=warmup,
        share_pool=share_pool,
        forward_fn=_forward,
        max_graphs=max_graphs,
    )
