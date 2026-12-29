# Rapid modeling audit

The shortest path through Codon is a PyTorch module or a small stack of blocks.
Use a pipeline when an experiment needs its training lifecycle. The model should
also work in an ordinary PyTorch loop.

## Try an architecture before allocating weights

```python
import torch
from torch import nn
from codon.block import RMSNorm, Stack


def build(width=32, depth=3):
    layers = [nn.Linear(width, width) for _ in range(depth)]
    return Stack(layers, final_norm=RMSNorm(width))


with torch.device("meta"):
    prototype = build()
    shape = prototype(torch.empty(2, 8, 32)).output.shape
    print(shape, prototype.count_params(), prototype.memory_footprint.parameters_bytes)
    # torch.Size([2, 8, 32]) 3200 12800 for float32

model = build()
result = model(torch.randn(2, 8, 32)).output
result.square().mean().backward()
assert all(p.grad is not None for p in model.parameters())
```

Create a fresh model for real data. Meta tensors carry shape and dtype information
without parameter storage. Operators that read tensor values can require real data.
Use independent layer instances unless weight sharing is deliberate. Stack accepts
native PyTorch modules and returns a StackOutput. Use `model.describe()` to check
how it will call each layer.

## Findings and decisions

| Area | Evidence | Decision |
| --- | --- | --- |
| Imports | The previous root imported training, optimizer, numerical and dataframe dependencies. 137 modules used a root wildcard import. | Resolve public attributes on first access. Internal modules import the names they use. Keep explicit application imports for minimal startup cost. |
| Dependency cycles | Pipeline callbacks previously requested the entire root, including the pipeline base loading the callbacks. The safe-code helper reached tokenization through the utils package. | Keep type-only pipeline imports behind TYPE_CHECKING. Load tokenizer, media and system information on demand. |
| Composition | BasicModel already combines 13 mixins. Stack validates forward signatures, accepts a sequence of layers and supports a final normalization. | Keep plain nn.Module support and document existing APIs before adding new base-class methods. |
| Diagnostics | count_params handles shared parameters. memory_footprint estimates optimizer state at eight bytes per trainable element and adds a temporary cache allowance. | Use parameters_bytes for storage. Treat training_static_bytes as an estimate. Measure peak activations and allocator overhead separately. |
| Naming | RMSNorm uses d_model, DenseFFN uses dim, and Linear uses in_features. Audio count_parameters accepts an arbitrary module and counts frozen parameters too. | Keep constructor keywords compatible. Adapt dimensions in the experiment factory. Use count_params(trainable_only=True) when reporting trainable weights. |
| Backend selection | MHA checks training mode, shape, cache and requested attention outputs. Audio acceleration has separate shape and dtype guards. | Test each backend against its reference under the actual workload. Preserve inference-only guards and benchmark cached decoding separately from training. |
| Legacy attention | MultiHeadAttentionLegacy still serves specialized variants alongside the current MHA implementation. | Split variants only after testing mask, cache and state-dict compatibility. Avoid deleting legacy implementations based on similar class names. |

## Local import measurements

Three alternating runs per revision used fresh Python processes on Windows with
PyTorch 2.13.0+cu132. Times below are cumulative medians from the start of the
import sequence. Local test workloads were running concurrently, so these numbers
are indicative. Module counts are a more stable regression signal.

| Import sequence | Before | After | Loaded Codon modules |
| --- | ---: | ---: | ---: |
| `import codon` | 4.475 s | 0.00074 s | 41 → 2 |
| Then BasicModel and codon.block.norm.RMSNorm | 4.589 s | 1.595 s | 173 → 25 |

These measurements exclude interpreter startup and model execution. The public
import tests check dependencies instead of imposing a machine-specific time limit.

## Import contract

Use explicit imports such as `from codon.block import Stack, RMSNorm`.
A wildcard import still resolves the entire exported namespace, including optional
dependencies. Importing Codon leaves application stdout and PYTHONIOENCODING alone.
Code relying on an incidental name in a leaf module should import it from its
defining package. The root exports and the existing Block and Ops exports remain
available. The public contract is tested in fresh processes to catch import cycles.

When adding a block or op, update its package's `_EXPORTS` and type-checking imports.
Keep feature-specific dependencies local to the feature. Run the following from
the repository root.

```shell
python -X utf8 -m pytest test/test_public_imports.py test/test_stack.py
python -X importtime -c "from codon import BasicModel; from codon.block import RMSNorm"
```

Compare fresh interpreters with the same PyTorch build. Loading a package facade,
loading PyTorch, and the first kernel compilation are separate costs.
