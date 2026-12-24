# Stack Module Documentation

## Overview

`Stack` is a sequential container for arbitrary `nn.Module` layers. It feeds each layer's tensor output into the next layer and adapts to what each layer's `forward` accepts and returns, so one class works for bare tensors, typed output objects, KV caches and stateful residual topologies.

Existing block classes keep their own layer APIs and `state_dict` layouts. `Stack` is additive; `Stack` and `HyperStack` share the model-level `ModelCache` convention used by the language models.

## Data Classes

### StackOutput

```python
@dataclass
class StackOutput:
    output: torch.Tensor
    aux_loss: Optional[torch.Tensor] = None
    attention_weights: Optional[List[Any]] = None
    hidden_states: Optional[List[torch.Tensor]] = None
    past_key_values: Optional[ModelCache] = None
    residual_state: Optional[Any] = None
```

| Field | Description |
|-------|-------------|
| `output` | Final hidden states, after `final_norm` when present |
| `aux_loss` | Sum of every layer's `.aux_loss`, or `None` |
| `attention_weights` | Collected layer weights when `output_attentions=True` |
| `hidden_states` | `[input, layer_1_out, ...]` before `final_norm` when `output_hidden_states=True` |
| `past_key_values` | The `ModelCache` used by this call (the same object passed in), or `None` when caching was disabled |
| `residual_state` | State of the last stateful layer, if any |

## Stack

### Constructor

```python
Stack(
    layers: Sequence[nn.Module],
    *,
    final_norm: Optional[nn.Module] = None,
    gradient_checkpointing: bool = False,
)
```

`layers` must be a non-empty sequence of modules and is stored in an `nn.ModuleList` as `self.layers`, so checkpoint keys are `layers.<i>.*` and `final_norm.*`.

`gradient_checkpointing=True` propagates through `BasicModel.set_checkpoint`; layers that already implement per-layer checkpointing use their own path.

Signature inspection happens once at construction. A required `forward` parameter that Stack cannot supply raises `TypeError` at construction instead of on the first forward pass.

### Calling convention

```python
stack(
    hidden_states,
    attention_mask=None,
    output_attentions=False,
    output_hidden_states=False,
    position_emb=None,
    embedding_start=0,
    embedding_pos=None,
    past_key_values=None,
    past_key_value=None,
    layer_kwargs=None,
    **extra_kwargs,
) -> StackOutput
```

- `hidden_states` is passed by keyword to layers that declare the name `hidden_states` (or only accept `**kwargs`), otherwise as the first positional argument. Positional-only first parameters are supported.
- The standard arguments `attention_mask`, `output_attentions`, `position_emb`, `embedding_start` and `embedding_pos` are forwarded only to layers that declare them, or to layers with `**kwargs`.
- Extra keyword arguments are validated against the union of accepted layer arguments, then forwarded only to the layers that can use them.
- `layer_kwargs={index: {...}}` targets one layer. It cannot override the reserved names `hidden_states`, `past_key_value` or `past_key_values`.
- `past_key_values` is a `ModelCache` keyed by layer index. It may be empty or partially filled: missing entries are allocated on demand, filled in place, and the same object is returned in `StackOutput.past_key_values`. Passing `None` disables caching. The singular `past_key_value` is a convenience alias accepted only by a one-layer stack. A legacy list/tuple with one entry per layer is also accepted and converted to a `ModelCache`.
- A layer failure is wrapped as `RuntimeError("Stack layer <i> (<ClassName>) failed: ...")` with the original exception as `__cause__`.

### Layer output protocol

A layer may return:

- a bare `torch.Tensor`, or
- an object with a tensor `.output` attribute.

Optional attributes are read from the object:

| Attribute | Handling |
|-----------|----------|
| `.aux_loss` | Summed across layers |
| `.attention_weights` | Collected when `output_attentions=True`; list/tuple entries are flattened |
| `.past_key_value` / `.past_key_values` | Written back into the `ModelCache` entry for that layer |
| `.residual_state` | Carried into the next layer when that layer is stateful |

Tuple outputs are not unpacked and raise a clear error including the layer index and class name.

### Stateful layers

Layers with `_stateful_residual = True` (built-in stateful topologies such as `residual='hyper'` and `residual='attn_res'`) exchange `.residual_state` between consecutive layers. The emitted tensor is still used for `output`, `hidden_states` and the final norm, matching `TransformerEncoder`.

If a stateful layer is followed by a non-stateful layer, Stack raises instead of silently dropping the state:

```
RuntimeError: Stack layer 0 (...) produced a residual_state,
but the next layer 1 (...) is not stateful ...
```

### Methods

| Method | Description |
|--------|-------------|
| `alloc_cache()` | Build a `ModelCache` keyed by layer index, using `layer.alloc_cache()` else `build_cache(layer.attn)`; non-cacheable layers are omitted |
| `describe()` | List per-layer call plans: class name, accepted keyword names, hidden-state mode, cache argument, stateful flag |
| `len(stack)` | Number of layers |
| `stack[i]` | Underlying `nn.ModuleList` indexing |
| `iter(stack)` | Iterate over layers |

## Examples

```python
import torch
import torch.nn as nn
from codon.block import EncoderLayer, Stack

# Homogeneous stack with a final norm.
stack = Stack(
    [EncoderLayer(model_dim=64, num_heads=4) for _ in range(3)],
    final_norm=nn.RMSNorm(64),
)
out = stack(x, attention_mask=mask)
print(out.output.shape)

# Heterogeneous stack: each layer receives only the arguments it accepts.
layers = Stack([nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)])
out = layers(x, output_hidden_states=True)
print(layers.describe())
```

### KV cache

```python
from codon.block import DecoderLayer, Stack

layers = Stack([
    DecoderLayer(model_dim=64, num_heads=4, num_kv_heads=2, idx=i)
    for i in range(2)
]).eval()

caches = layers.alloc_cache()          # a ready-to-use ModelCache
prefill = layers(prompt, past_key_values=caches)
assert prefill.past_key_values is caches
step = layers(next_token, past_key_values=caches, embedding_start=prompt.shape[1])
```

### Stateful residual topology

```python
from codon.block import Stack, TransformerEncoder

encoder = TransformerEncoder(
    model_dim=64, num_heads=4, num_kv_heads=2, num_layers=2,
    residual='hyper', residual_kwargs={'num_streams': 3},
    final_norm=False,
)
stack = Stack(list(encoder.layers))
out = stack(x, output_attentions=True, output_hidden_states=True)
assert out.residual_state is not None
```

## Compatibility notes

- `TransformerEncoder`, `DecoderLayer` and `HybridDecoder` keep their own output classes. `HyperStack` and `Stack` both allocate and accept `ModelCache`; `Stack` is still additive.
- `HyperStack.alloc_cache()` returns a `ModelCache` keyed by `(block_index, sublayer_index)`. Its forward also accepts the old nested list for compatibility and converts it; `use_cache=True` auto-allocation inside forward is deprecated in favour of passing `stack.alloc_cache()`.
- `Stack` collects attention weights into one list; unlike `TransformerEncoder`, list/tuple weights returned by a layer are flattened.
- `alloc_cache()` returns a `ModelCache`; layers that do not support caching are omitted. Empty/partial caches are filled by the next forward.
- `Stack` adds no hooks, registry or implicit tuple unpacking. Use `layer_kwargs` when a layer needs options beyond the standard arguments.
