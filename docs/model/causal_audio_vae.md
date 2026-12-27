# Causal Audio VAE

A parameterizable causal waveform autoencoder: a causal convolution stem plus
sliding-window causal Transformer encoder, and a latent projection plus causal
transposed-convolution / residual decoder. The default configuration has
**24,000,000 encoder + 18,000,000 decoder = 42,000,000** learnable parameters;
every structural dimension, width, kernel, stride, normalization epsilon,
activation, dropout and attention option is a constructor argument.

The `CausalAudioVAE` model wrapper (autoencoder contract, output type, default
presets) lives in `codon/block/vae/causal_audio_vae.py`. The reusable encoder /
decoder blocks live in `codon/block/vae/causal_audio.py`, with the decoder
residual / upsampling blocks in `codon/block/vae/blocks.py` and the causal
Transformer blocks in `codon/block/vae/transformer.py`.

## Model Contract

`CausalAudioVAE` subclasses `AudioAutoencoder` (and therefore `Autoencoder`):

| Method | Returns / expects |
|---|---|
| `forward(x, sample_rate=None)` | `CausalAudioVAEOutput` with `reconstruction` cropped to the original waveform length |
| `encode(x, state=None)` | `CausalAudioVAEOutput(latent=..., aux={'length', 'frames'})` |
| `decode(latent, target_length=None, state=None)` | waveform tensor; accepts a latent tensor or any `AutoencoderOutput` |
| `preprocess(x, sample_rate=None)` | validates `sample_rate` and right-pads to a multiple of `hop_length` (inherited from `AudioAutoencoder`) |
| `encode_chunk / decode_chunk / forward_chunk` | streaming tensor helpers using explicit states |

```python
import torch
from codon.block.vae import CausalAudioVAE

model = CausalAudioVAE().eval()          # 42M parameter default preset
audio = torch.randn(1, 1, 16000)         # 16 kHz mono waveform
with torch.no_grad():
    out = model(audio)
print(out.reconstruction.shape)          # [1, 1, 16000]
print(out.latent.shape)                  # [1, 96, 50], hop_length = 320
```

## Default Preset

### Encoder (`CausalAudioVAEEncoder`)

`input_channels=1`, `stem_channels=(32, 96, 192)`, `model_dim=320`,
`num_layers=14`, `num_heads=5`, `swiglu_hidden=1312`, `latent_dim=96`,
`kernel_size=7`, `strides=(4, 4, 4, 5)`, `window_size=64`.

- Stem: causal `Conv1d` (bias) + channel-first `LayerNorm` + activation.
- Transformer: pre-norm `CausalTransformerBlock` with sliding-window causal
  `MultiHeadAttention` (`window_size` counts attended tokens including the
  query) and bias-free `MLP.SwiGLU`.
- Output: `LayerNorm(model_dim) → Linear(model_dim, latent_dim) → LayerNorm(latent_dim)`.

### Decoder (`CausalAudioVAEDecoder`)

`latent_dim=96`, `model_dim=704`, `up_channels=(704, 576, 480, 320)`,
`num_res_blocks=(2, 2, 1, 2)`, `strides=(5, 4, 4, 4)`, `kernel_size=3`,
`final_kernel_size=7`, `output_channels=1`, `final_bias=False`.

- Latent: `Linear(latent_dim, model_dim)` + `LayerNorm(model_dim)`.
- Four `CausalUpsampleBlock`s: `CausalConvTranspose` (kernel defaults to
  `2 * stride`) + `LayerNorm` + activation + `num_res_blocks` causal residual
  blocks.
- Final causal convolution to `output_channels`; `final_bias=False` in the
  default preset is what makes the total exactly 42,000,000. The default is
  still configurable (`final_bias=True` is accepted).

## Parameterization

Both encoder and decoder accept their own keyword arguments or a config
mapping. Passing mappings is convenient for presets and research sweeps:

```python
import torch
from codon.block.vae import CausalAudioVAE

small = CausalAudioVAE(
    encoder_config=dict(
        input_channels=1, stem_channels=(8, 12), model_dim=16,
        num_layers=2, num_heads=2, swiglu_hidden=24, latent_dim=8,
        kernel_size=3, strides=(2, 4, 5), window_size=4,
    ),
    decoder_config=dict(
        latent_dim=8, model_dim=12, up_channels=(12, 8, 6),
        num_res_blocks=(1, 1, 1), strides=(5, 4, 2), kernel_size=3,
        final_kernel_size=3, output_channels=1, final_bias=True,
    ),
)
x = torch.randn(2, 1, 327)
assert small(x).reconstruction.shape == (2, 1, 327)
```

Other knob examples:

- `CausalAudioVAEEncoder(..., activation=None, dropout=0.1, attn_dropout=0.0, qk_norm=True, use_gate=True, attention_bias=True, mlp_bias=True, num_kv_heads=2, rope_dim=64, chunk_size=16, chunk_window_size=2, sink_chunks=1)`
- `CausalAudioVAEEncoder(..., stem_dilation=1, stem_groups=1, stem_bias=False, stem_weight_norm=True, latent_bias=False)`
- `CausalAudioVAEDecoder(..., upsample_kernel_size=..., upsample_dilation=..., upsample_groups=..., upsample_bias=False, upsample_weight_norm=True, res_dilation=..., res_groups=..., res_bias=False, res_weight_norm=True, residual_scale=0.5, final_weight_norm=True)`
- `CausalAudioVAE(..., sample_rate=None, scaling_factor=4.0)` — `sample_rate=None` disables sample-rate validation; `scaling_factor` is convention metadata for downstream latent diffusion.

The reusable blocks are exported directly:

```python
from codon.block.vae import (
    CausalAudioVAEEncoder, CausalAudioVAEDecoder,
    CausalAudioEncoderState, CausalAudioDecoderState, CausalAudioVAEState,
    CausalResidualBlock, CausalUpsampleBlock, CausalUpsampleState,
    CausalTransformerBlock, CausalSelfAttention, SwiGLUFFN,
)

block = CausalResidualBlock(32, kernel_size=3, dilation=2, activation='silu')
upsample = CausalUpsampleBlock(16, 32, stride=4, num_res_blocks=1)
transformer = CausalTransformerBlock(64, 4, swiglu_hidden=160, window_size=32)
```

## Streaming / Chunked Inference

All causal convolution and upsampling blocks accept explicit streaming state;
the encoder combines `CausalConvState` per stem layer with one `KVLayerCache`
per Transformer block, and the decoder combines `CausalUpsampleState` and
`CausalConvState`. `CausalAudioVAE.init_state(batch_size, device, dtype)`
creates the full `CausalAudioVAEState` (with `reset()` and `to()`).

```python
import torch
from codon.block.vae import CausalAudioVAE

model = CausalAudioVAE().eval()
state = model.init_state(batch_size=1)
audio = torch.randn(1, 1, 4000)

with torch.no_grad():
    latent_parts = []
    for start in range(0, audio.shape[-1], 1000):
        chunk = audio[..., start:start + 1000]
        latent_parts.append(model.encode_chunk(chunk, state.encoder))
    latent = torch.cat(latent_parts, dim=-1)

    wave_parts = []
    for start in range(0, latent.shape[-1], 2):
        chunk = latent[..., start:start + 2]
        wave_parts.append(model.decode_chunk(chunk, state.decoder))
    waveform = torch.cat(wave_parts, dim=-1)
```

Use `model.forward_chunk(audio_chunk, state)` to run encoder + decoder on one
waveform chunk. Streaming is exact for arbitrary chunk splits (up to floating
point round-off); use `eval()` for deterministic normalization. The research
prototype in `research/model.py` is a compatibility wrapper around this
implementation and keeps tensor-returning `encode`/`decode`/`forward` call
sites working.

## Related Documentation

- [Autoencoder base classes](autoencoder.md)
- [VAE blocks](../block/vae.md) — `CausalAudioVAEEncoder`, `CausalAudioVAEDecoder`,
  `CausalResidualBlock`, `CausalUpsampleBlock`, `CausalTransformerBlock`
- [Convolution blocks](../block/conv.md) — `CausalConv`, `CausalConvTranspose`
