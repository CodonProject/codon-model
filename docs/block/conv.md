# Convolution Module Documentation

## Overview

The convolution module provides various convolutional building blocks for deep learning, including causal convolutions (with streaming chunk state), causal transposed convolutions, residual blocks, depthwise separable convolutions, squeeze-and-excitation blocks, and SE-Res2Net blocks.

## Functions

### calculate_causal_layer()

Calculates the required number of layers and receptive field for causal convolution.

```python
def calculate_causal_layer(step: int, kernel_size: int = 3) -> Tuple[int, int]
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| step | int | - | Target sequence length or number of time steps |
| kernel_size | int | 3 | Kernel size |

**Returns:** Tuple of `(L, R)` where:
- `L`: Required number of layers
- `R`: Final receptive field size

**Example:**

```python
from codon.block import calculate_causal_layer

layers, receptive_field = calculate_causal_layer(step=1024, kernel_size=3)
print(f"Layers needed: {layers}")
print(f"Receptive field: {receptive_field}")
```

---

## Classes

### CausalConv

Causal N-D convolution layer (1D / 2D / 3D) implemented via dilated
convolution and causal padding. Causal zero padding is applied to the left of
every spatial axis, so the output at coordinate `(i_0, ..., i_k)` only depends
on input coordinates with `j_m <= i_m` on every spatial axis `m`.

#### Constructor

```python
CausalConv(
    in_channels: int,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, ...]] = 3,
    dilation: Union[int, Tuple[int, ...]] = 1,
    norm: str = None,
    activation: str = 'leaky_relu',
    leaky_relu: float = 0.1,
    use_res: bool = True,
    dropout: float = 0.2,
    stride: Union[int, Tuple[int, ...]] = 1,
    bias: bool = True,
    weight_norm: bool = True,
    dim: int = 1
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| in_channels | int | - | Number of input channels |
| out_channels | int | - | Number of output channels |
| kernel_size | int or tuple | 3 | Kernel size(s), one per spatial axis |
| dilation | int or tuple | 1 | Dilation factor(s), one per spatial axis |
| norm | str | None | Normalization type ('batch', 'group', 'layer', 'instance') |
| activation | str | 'leaky_relu' | Activation function type |
| leaky_relu | float | 0.1 | Negative slope for LeakyReLU |
| use_res | bool | True | Whether to use residual connection |
| dropout | float | 0.2 | Dropout probability |
| stride | int or tuple | 1 | Convolution stride(s); streaming output frames follow the global frame grid |
| bias | bool | True | Whether the convolution has a bias term |
| weight_norm | bool | True | Whether to apply parametrized weight normalization to the convolution |
| dim | int | 1 | Convolution dimensionality: `1` (Conv1d), `2` (Conv2d), or `3` (Conv3d) |

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| block | ConvBlock | Main convolution block |
| downsample | ConvBlock | Downsampling layer for residual connection |
| padding | int or tuple | Causal left padding applied per spatial axis (`(kernel_size - 1) * dilation`) |
| use_res | bool | Whether residual connection is enabled |
| stride | int or tuple | Convolution stride(s) |
| weight_norm | bool | Whether weight normalization is enabled |
| dim | int | Convolution dimensionality |

`use_res=True` requires `stride=1` on every spatial axis (so the residual and
output shapes match).

#### forward()

```python
def forward(
    self,
    x: torch.Tensor,
    state: Optional[CausalConvState] = None,
) -> torch.Tensor
```

**Input shape:** `[Batch, in_channels, *Spatial]` with `len(Spatial) == dim`

**Output shape:** `[Batch, out_channels, *ceil(Spatial_i / stride_i)]` for a
full sequence. For a streaming chunk, only the newly produced frames along the
last spatial axis are returned.

#### Example Usage

```python
import torch
from codon.block import CausalConv

conv = CausalConv(
    in_channels=64,
    out_channels=128,
    kernel_size=3,
    dilation=2,
    norm='batch',
    activation='leaky_relu'
)

x = torch.randn(2, 64, 128)
output = conv(x)
print(f"Output shape: {output.shape}")  # [2, 128, 128]
```

#### 2D / 3D Example

```python
import torch
from codon.block import CausalConv

conv2d = CausalConv(4, 8, kernel_size=3, dim=2, norm=None,
                    activation=None, use_res=False, dropout=0.0)
x2d = torch.randn(2, 4, 16, 20)
y2d = conv2d(x2d)
assert y2d.shape == (2, 8, 16, 20)

conv3d = CausalConv(2, 3, kernel_size=3, dim=3, norm=None,
                    activation=None, use_res=False, dropout=0.0)
x3d = torch.randn(1, 2, 4, 5, 6)
y3d = conv3d(x3d)
assert y3d.shape == (1, 3, 4, 5, 6)
```

`kernel_size`, `stride`, and `dilation` may also be tuples with one value per
spatial axis, e.g. `CausalConv(4, 8, kernel_size=(3, 4), stride=(2, 3),
dilation=(1, 2), dim=2, use_res=False)`.

#### Streaming / Chunked Inference

Causal convolutions can process arbitrarily sized chunks without changing the
result of a full-sequence call. Create a state with `init_state(batch_size)`
once, pass it on every chunk, and `reset()` it between sequences:

```python
import torch
from codon.block import CausalConv

conv = CausalConv(64, 128, kernel_size=3, stride=2, norm=None,
                  activation=None, use_res=False, dropout=0.0).eval()

x = torch.randn(2, 64, 100)
state = conv.init_state(2)

chunks = []
position = 0
for size in (17, 3, 40, 50):
    chunk = x[..., position:position + size]
    position += size
    chunks.append(conv(chunk, state=state))

streamed = torch.cat(chunks, dim=-1)
with torch.no_grad():
    expected = conv(x)
assert torch.allclose(streamed, expected, atol=1e-5)

# Next sequence
state.reset()
```

`CausalConvState` stores:

| Field | Description |
|-------|-------------|
| `history` | Last `padding_last` input frames along the last spatial axis (`[Batch, in_channels, *other_spatial, padding_last]`); for `dim > 1` allocated lazily on the first streaming call |
| `total` | Absolute number of input steps consumed along the last spatial axis; used to align strided outputs to the global frame index grid |
| `batch_size` | Batch size recorded by `init_state`; mismatches raise `ValueError` |

The state is updated in place by `forward(x, state=...)`. `state.to(device=...,
dtype=...)` moves the cached history and `state.reset()` zeroes it. Use
`state=None` (the default) for stateless/full-sequence calls. Streaming
equivalence assumes deterministic layers, so run in `eval()` mode when the
block uses BatchNorm or Dropout.

For `dim > 1`, streaming chunks are split along the **last** spatial axis
(e.g. the width for 2D inputs). The preceding spatial axes must keep the same
size in every chunk; causal padding on those axes is applied independently to
each chunk.

#### Static Methods

**auto_block()** - Automatically builds multiple causal convolution blocks:

```python
@staticmethod
def auto_block(
    in_channels: int,
    out_channels: int,
    step: int,
    kernel_size: int = 3,
    norm: str = None,
    activation: str = 'leaky_relu',
    leaky_relu: float = 0.1,
    use_res: bool = True,
    dropout: float = 0.2,
    dim: int = 1
) -> nn.Sequential
```

**manual_block()** - Manually builds causal convolution blocks:

```python
@staticmethod
def manual_block(
    in_channels: int,
    num_channels: List[int],
    kernel_size: int = 3,
    ...,
    dim: int = 1
) -> nn.Sequential
```

---

### CausalConvTranspose

Causal N-D transposed convolution (1D / 2D / 3D causal upsampler) with optional
streaming state. Each input frame at global index `i` along the last spatial
axis expands to output positions starting at `i * stride_last`; the trailing
tail beyond `input_frames * stride_last` is cropped. Along the preceding
spatial axes the output is cropped as well, to `input_size * stride`. With the
default `kernel_size = 2 * stride` per axis, it is equivalent to
`ConvTranspose1d/2d/3d(k=2s, stride=s, padding=0)` followed by cropping the
trailing tail, which has no future-input dependency.

#### Constructor

```python
CausalConvTranspose(
    in_channels: int,
    out_channels: int,
    stride: Union[int, Tuple[int, ...]],
    kernel_size: Union[int, Tuple[int, ...]] = None,   # defaults to 2 * stride per axis
    dilation: Union[int, Tuple[int, ...]] = 1,
    groups: int = 1,
    bias: bool = True,
    weight_norm: bool = False,
    dim: int = 1
)
```

**Requirement:** for every spatial axis,
`dilation_i * (kernel_size_i - 1) + 1 >= stride_i`.

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| conv | nn.ConvTranspose1d/2d/3d | Underlying transposed convolution (possibly wrapped by weight norm) |
| dim | int | Convolution dimensionality: `1`, `2` or `3` |
| stride | int or tuple | Upsampling stride(s) |
| kernel_size | int or tuple | Kernel size(s) |
| dilation | int or tuple | Dilation factor(s) |
| history_frames | int | `floor(dilation_last * (kernel_size_last - 1) / stride_last)`; number of past input frames along the last spatial axis cached by the streaming state |
| output_overlap | int | `dilation_last * (kernel_size_last - 1) - (stride_last - 1)`; number of output samples from already consumed frames that spill into the next chunk |

#### forward()

```python
def forward(
    self,
    x: torch.Tensor,
    state: Optional[CausalConvTransposeState] = None,
) -> torch.Tensor
```

**Input shape:** `[Batch, in_channels, *Spatial]` with `len(Spatial) == dim`

**Output shape:** `[Batch, out_channels, *(Spatial_i * stride_i)]`

#### Streaming Example

```python
import torch
from codon.block import CausalConvTranspose

up = CausalConvTranspose(64, 32, stride=4, kernel_size=8).eval()
latent = torch.randn(2, 64, 11)
state = up.init_state(2)

parts = [up(latent[..., start:start + size], state=state)
         for start, size in ((0, 3), (3, 1), (4, 7))]
streamed = torch.cat(parts, dim=-1)
with torch.no_grad():
    assert torch.allclose(streamed, up(latent), atol=1e-5)
```

`CausalConvTransposeState.history` caches the last `history_frames` input
frames for inspection, while `CausalConvTransposeState.tail` caches the
`output_overlap` future output samples contributed by already consumed
frames. Streaming convolves only the new chunk and folds in `tail`, instead
of re-running the transposed convolution on `history + x`, which avoids
recomputing `history_frames * stride_last` output samples per chunk.
`reset()` clears both caches, `to(device=..., dtype=...)` moves them, and
`total` counts consumed input frames along the last spatial axis. For
`dim > 1`, streaming chunks are split along the **last** spatial axis
(e.g. width for 2D inputs); preceding spatial axes must keep the same size in
every chunk, and the history shape is
`[Batch, in_channels, *other_spatial, history_frames]` (allocated lazily on
the first streaming call) and the tail shape is
`[Batch, out_channels, *out_spatial, output_overlap]`. Streaming equivalence
assumes deterministic layers (use `eval()` with BatchNorm/Dropout).

```python
from codon.block import CausalConvTranspose

up2d = CausalConvTranspose(
    8, 4, stride=(2, 3), kernel_size=(4, 6), dim=2,
).eval()
x = torch.randn(2, 8, 5, 7)
assert up2d(x).shape == (2, 4, 10, 21)

state = up2d.init_state(2)
parts = [up2d(x[..., start:end], state=state)
         for start, end in ((0, 2), (2, 3), (3, 7))]
assert torch.allclose(torch.cat(parts, dim=-1), up2d(x), atol=1e-5)
```

---

### ConvBlock

General Convolution Block (Conv-Norm-Act-Dropout).

#### Constructor

```python
ConvBlock(
    in_channels: int,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, ...]] = 3,
    stride: Union[int, Tuple[int, ...]] = 1,
    padding: Union[int, Tuple[int, ...], str] = 0,
    dilation: Union[int, Tuple[int, ...]] = 1,
    groups: int = 1,
    bias: bool = True,
    dim: int = 2,
    norm: str = 'batch',
    activation: str = 'relu',
    dropout: float = 0.0,
    pre_norm: bool = False,
    leaky_relu: float = 0.1,
    act_before_norm: bool = False
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| in_channels | int | - | Number of input channels |
| out_channels | int | - | Number of output channels |
| kernel_size | int or tuple | 3 | Kernel size |
| stride | int or tuple | 1 | Stride |
| padding | int or tuple or str | 0 | Padding |
| dilation | int or tuple | 1 | Dilation factor |
| groups | int | 1 | Number of groups |
| bias | bool | True | Whether to use bias |
| dim | int | 2 | Convolution dimension (1, 2, 3) |
| norm | str | 'batch' | Normalization type |
| activation | str | 'relu' | Activation function type |
| dropout | float | 0.0 | Dropout probability |
| pre_norm | bool | False | Whether to use Pre-Norm structure |
| leaky_relu | float | 0.1 | Negative slope for LeakyReLU |
| act_before_norm | bool | False | With `pre_norm=False`, apply activation before normalization (TDNN / SpeechBrain style) instead of the default norm-then-activation order |

#### forward()

```python
def forward(self, x: torch.Tensor) -> torch.Tensor
```

**Example Usage:**

```python
import torch
from codon.block import ConvBlock

conv_block = ConvBlock(
    in_channels=3,
    out_channels=64,
    kernel_size=3,
    stride=1,
    padding=1,
    norm='batch',
    activation='gelu',
    dim=2
)

x = torch.randn(2, 3, 32, 32)
output = conv_block(x)
print(f"Output shape: {output.shape}")  # [2, 64, 32, 32]
```

---

### DepthwiseSeparableConv

Depthwise Separable Convolution Block.

#### Constructor

```python
DepthwiseSeparableConv(
    in_channels: int,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, ...]] = 3,
    stride: Union[int, Tuple[int, ...]] = 1,
    padding: Union[int, Tuple[int, ...], str] = 1,
    dilation: Union[int, Tuple[int, ...]] = 1,
    bias: bool = False,
    dim: int = 2,
    norm: str = 'batch',
    activation: str = 'relu',
    dropout: float = 0.0,
    use_res: bool = True
)
```

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| depthwise | ConvBlock | Depthwise convolution block |
| pointwise | ConvBlock | Pointwise convolution block |
| use_res | bool | Whether to use residual connection |

#### Example Usage

```python
import torch
from codon.block import DepthwiseSeparableConv

conv = DepthwiseSeparableConv(
    in_channels=32,
    out_channels=64,
    kernel_size=3,
    stride=1,
    padding=1,
    norm='batch',
    activation='relu'
)

x = torch.randn(2, 32, 32, 32)
output = conv(x)
print(f"Output shape: {output.shape}")  # [2, 64, 32, 32]
```

---

### ResBasicBlock

Residual Basic Block for ResNet-style architectures.

#### Constructor

```python
ResBasicBlock(
    in_channels: int,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, ...]] = 3,
    stride: Union[int, Tuple[int, ...]] = 1,
    padding: Union[int, Tuple[int, ...], str] = 1,
    dilation: Union[int, Tuple[int, ...]] = 1,
    groups: int = 1,
    bias: bool = False,
    dim: int = 2,
    norm: str = 'batch',
    activation: str = 'relu',
    dropout: float = 0.0,
    variant: str = 'original'
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| variant | str | 'original' | Variant type ('original' or 'pre_act') |

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| conv1 | ConvBlock | First convolution block |
| conv2 | ConvBlock | Second convolution block |
| downsample | ConvBlock | Downsampling block |
| act | nn.Module | Activation function |
| variant | str | Variant type |

#### Example Usage

```python
import torch
from codon.block import ResBasicBlock

block = ResBasicBlock(
    in_channels=64,
    out_channels=128,
    stride=2,
    norm='batch',
    activation='relu',
    variant='pre_act'
)

x = torch.randn(2, 64, 32, 32)
output = block(x)
print(f"Output shape: {output.shape}")  # [2, 128, 16, 16]
```

---

### SEBlock

Squeeze-and-Excitation block for 1D, 2D and 3D feature maps.

```python
SEBlock(channels: int, reduction: int = 16, dim: int = 2, bias: bool = False)
```

The squeeze step pools each channel with `AdaptiveAvgPool{1,2,3}d(1)`. For
`dim=1`, passing `lengths=[B]` to `forward` uses a masked mean over valid
frames instead, which is required by streaming audio / speaker models
(e.g. ECAPA-TDNN). The excitation is a two-layer bottleneck
`Linear(C, C // reduction) -> ReLU -> Linear(C // reduction, C) -> Sigmoid`.
`bias` controls the bias terms of the two linear layers (`SERes2Block` enables
them to match the SpeechBrain ECAPA-TDNN parameterization).

```python
import torch
from codon.block import SEBlock

se = SEBlock(channels=64, reduction=8, dim=1)
x = torch.randn(2, 64, 120)
y = se(x)                          # [2, 64, 120]
y_masked = se(x, lengths=torch.tensor([120, 80]))
```

---

### SERes2Block

Squeeze-and-Excitation Res2Net block, configurable for 1D/2D/3D inputs.
It is the core block of speech models such as ECAPA-TDNN.

```python
SERes2Block(
    in_channels: int,
    out_channels: Optional[int] = None,
    kernel_size: int = 3,
    dilation: int = 1,
    scale: int = 8,
    se_reduction: int = 16,
    dim: int = 1,
    norm: str = 'batch',
    activation: str = 'relu',
    dropout: float = 0.0,
)
```

The channels are split into `scale` groups processed by a hierarchical
Res2Net branch stack, fused by a pointwise TDNN (`ConvBlock`) and recalibrated
by [SEBlock](#seblock). A pointwise shortcut is added when
`in_channels != out_channels`. `SERes2NetBlock` is an alias for
`SERes2Block`. `out_channels` must be divisible by `scale`.

```python
from codon.block import SERes2Block

block = SERes2Block(64, 64, kernel_size=3, dilation=2, scale=4, dim=1)
assert block(torch.randn(2, 64, 120)).shape == (2, 64, 120)
```

---

### Causal Residual / Upsample Blocks

`CausalResidualBlock`, `CausalUpsampleBlock` and `CausalUpsampleState` now
live in the [VAE Blocks](vae.md) package (`codon.block.vae`).

---

## Usage Patterns

### Building a WaveNet-like Model

```python
import torch.nn as nn
from codon.block import CausalConv

class WaveNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=256, num_layers=10):
        super().__init__()
        self.layers = nn.Sequential(*[
            CausalConv(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                kernel_size=3,
                dilation=2 ** i,
                norm='layer',
                activation='leaky_relu'
            )
            for i in range(num_layers)
        ])
    
    def forward(self, x):
        return self.layers(x)

model = WaveNet(num_layers=10)
x = torch.randn(2, 1, 1024)
output = model(x)
print(f"Output shape: {output.shape}")  # [2, 256, 1024]
```

### Building a Simple ResNet

```python
import torch.nn as nn
from codon.block import ResBasicBlock

class SimpleResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvBlock(3, 64, kernel_size=7, stride=2, padding=3)
        self.layer1 = nn.Sequential(
            ResBasicBlock(64, 64),
            ResBasicBlock(64, 64)
        )
        self.layer2 = nn.Sequential(
            ResBasicBlock(64, 128, stride=2),
            ResBasicBlock(128, 128)
        )
    
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return x

model = SimpleResNet()
x = torch.randn(2, 3, 224, 224)
output = model(x)
print(f"Output shape: {output.shape}")  # [2, 128, 56, 56]
```
