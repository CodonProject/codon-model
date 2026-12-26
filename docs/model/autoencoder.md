# Autoencoder（音频 / 图像自编码器基类）

`codon/model/types/` 提供通用自编码器基类，供 DAC、MotifV1 等模型复用，并与 DiT / 采样器配合使用（latent 扩散约定：`z = encode(x).latent * scaling_factor`）。

## 继承结构

```
BasicModel
└── Autoencoder
    ├── AudioAutoencoder          # 音频（[B, C, T]）
    │   └── DAC
    └── ImageAutoencoder          # 图像（[B, C, H, W]）
        └── AutoencoderVisionModel  # Motif 兼容层（_encode / _decode 钩子）
            └── MotifV1
```

## AutoencoderOutput

所有 encode / decode / forward 输出统一为 `AutoencoderOutput`（`codon.model.types.AutoencoderOutput`）：

| 字段 | 类型 | 说明 |
|------|------|------|
| `reconstruction` | `Tensor \| None` | forward 的重建结果（encode 为 None） |
| `latent` | `Tensor \| None` | 编码器输出的 latent（量化后的 z） |
| `codes` | `Tensor \| None` | 离散 codebook 索引 |
| `hidden_states` | `Tensor \| None` | 量化前的连续表示 / 最后一层隐藏状态 |
| `losses` | `Dict[str, Tensor]` | 模型内部正则损失，如 `'vq/commitment_loss'`、`'vq/codebook_loss'`、`'quant'` |
| `aux` | `Dict[str, Any]` | 额外元数据，如 `grid_shape`、`original_shape`、`length` |

模型专属输出继承它并保留旧字段别名（构造时双向同步）：

- `DACOutput(AutoencoderOutput)`：新增 `latents`（各 quantizer 拼接的投影）。
- `AutoVisionEncoderOutput(AutoencoderOutput)`：新增 `z_q`、`loss`、`indices`、`grid_shape`、`entropy`、`perplexity`；别名映射 `latent ↔ z_q`、`codes ↔ indices`、`losses['quant'] ↔ loss`、`aux['grid_shape'] ↔ grid_shape`。
- `AutoVisionDecoderOutput(AutoencoderOutput)`：新增 `reconstructed`、`grid_shape`；别名映射 `reconstruction ↔ reconstructed`、`aux['grid_shape'] ↔ grid_shape`。

## Autoencoder

```python
class Autoencoder(BasicModel):
    modality: ClassVar[Optional[str]] = None   # 'audio' / 'image'
    latent_dim: Optional[int] = None
    latent_channels: Optional[int] = None
    scaling_factor: float = 1.0
```

### 接口

| 方法 | 说明 |
|------|------|
| `encode(x, **kwargs) -> AutoencoderOutput` | 编码，`reconstruction=None` |
| `decode(latent_or_output, **kwargs) -> Tensor \| AutoencoderOutput` | 同时接受 `AutoencoderOutput`（取 `.latent`）与裸 latent Tensor |
| `forward(x, **kwargs) -> AutoencoderOutput` | encode → decode，填好 `reconstruction` 并裁回原尺寸 |

- 基类三个方法默认抛 `NotImplementedError`，中间抽象层可不实现。
- 具体子类在类创建（import）阶段校验：
  - `modality` 只能为 `None` / `'audio'` / `'image'`；
  - 若子类定义了 `forward`，签名必须接受名为 `x` 的参数或 `**kwargs`，否则抛 `TypeError`（与 `CausalLanguageModel` 对 `input_ids` 的校验一致）。
- 预留元数据属性供下游使用：`latent_dim` / `latent_channels` / `scaling_factor`。

## AudioAutoencoder

```python
class AudioAutoencoder(Autoencoder):
    modality = 'audio'
    sample_rate: Optional[int] = None
    hop_length: Optional[int] = None
```

- 波形 `[B, C, T]` → latent `[B, latent_dim, T // hop_length]`。
- `preprocess(audio_data, sample_rate=None)`：`self.sample_rate` 已声明时校验采样率（不符抛 `ValueError`），并右 pad 到 `hop_length` 的倍数；未声明时不处理。

### 示例（DAC）

```python
import torch
from codon.impl import DAC, DACOutput

model = DAC(sample_rate=44100)                      # 默认 44.1 kHz / 9 codebooks
waveform = torch.randn(1, 1, 44100)

out = model(waveform, sample_rate=44100)
assert isinstance(out, DACOutput)
out.reconstruction      # [1, 1, 44100]，自动 pad 后裁回原长
out.latent              # [1, 1024, T // 512] 量化 latent
out.codes               # [1, 9, T // 512]
out.latents             # [1, 72, T // 512]
out.losses              # {'vq/commitment_loss': ..., 'vq/codebook_loss': ...}
out.hidden_states       # 编码器输出（量化前）

z = model.encode(model.preprocess(waveform))
audio = model.decode(z)         # 也接受 DACOutput / AutoencoderOutput
model.sample_rate, model.hop_length, model.latent_channels
```

## ImageAutoencoder

```python
class ImageAutoencoder(Autoencoder):
    modality = 'image'
    in_channels: Optional[int] = None
    out_channels: Optional[int] = None
    downsample_factor: Optional[int] = None
```

- 图像 `[B, C, H, W]` → latent `[B, latent_dim, H // r, W // r]`（patch 模型可把网格放在 `aux['grid_shape']`）。
- 对齐辅助（可选参数）：
  - `pad_to_multiple(x, multiple=None) -> (padded, original_shape)`：右/下零 pad 到 `multiple` 的倍数，默认取 `self.downsample_factor`；无需 padding 时原样返回。
  - `crop_to_shape(x, shape) -> Tensor`：裁剪到 `(height, width)`。

### 示例（MotifV1）

```python
import torch
from codon.motif import MotifV1

model = MotifV1(patch_size=12, latent_dim=256)
image = torch.randn(1, 3, 100, 100)       # 非 patch 整数倍

out = model(image)                        # 默认 pad_to_multiple=True：pad 到 108 后裁回 100
out.reconstruction.shape                  # [1, 3, 100, 100]
out.latent is out.z_q                     # True
out.codes is out.indices                  # True
out.losses['quant'] is out.loss           # True
out.grid_shape                            # (9, 9)，patch 网格
out.aux['original_shape']                 # (100, 100)

out_nopad = model(image, pad_to_multiple=False)   # 不 pad：按整除部分切 patch，重建对齐 patch 网格

enc = model.encode(image)                 # AutoVisionEncoderOutput
dec = model.decode(enc)                   # AutoVisionDecoderOutput，reconstructed 为 patch 张量
dec.reconstructed.shape                   # [N, out_features, patch_size, patch_size]
```

`AutoencoderVisionModel` 作为 Motif 兼容层继承 `ImageAutoencoder`，沿用 `_encode` / `_decode` 钩子与 `compute_psnr`；`forward` 未覆盖时仍抛 `NotImplementedError`。

## 与扩散模型配合

```python
out = model(x)                            # AutoencoderOutput
z = out.latent * model.scaling_factor     # DiT 训练使用的 latent 约定
# ... DiT + sampler 生成 z_gen ...
reconstruction = model.decode(z_gen / model.scaling_factor)
```

- 基类 `scaling_factor` 默认 `1.0`（DAC、MotifV1 均未额外缩放）；模型如采用不同约定，直接覆盖该属性。
- 音频模型额外声明 `sample_rate` / `hop_length`，图像模型声明 `downsample_factor` / `in_channels` / `out_channels`，供工具链自行读取。
