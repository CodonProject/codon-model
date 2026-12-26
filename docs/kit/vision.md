# Vision Training Documentation

Vision training has moved from the old `codon.kit.train.vision.auto_vision_train`
one-off helper to the full pipelines in **`codon.pipeline.image`**. See
[Training Pipelines](../pipeline.md) for configuration details and CLI examples.

## Available Pipelines

| Task | Class | Notes |
|------|-------|-------|
| Classification | `ImageClassificationPipeline` | ResNet / ConvNeXt / MobileNetV3 / DINOv3ViT backbone wrapper |
| Autoencoder | `ImageAutoencoderPipeline` | MotifV1 reconstruction + LFQ quant + optional perceptual / GAN losses |
| Diffusion | `ImageDiffusionPipeline` | Pixel or latent DiT, DDPM or flow matching, optional REPA |

All three share `ImagePipelineBase`, which provides EMA, gradient accumulation,
checkpointing / resume, progress callbacks and a `BasicPipeline`-compatible
`train_step` / `evaluate` interface.

## Example

```python
from codon.data.image import ImageDataset
from codon.pipeline.image import (
    ImageAutoencoderConfig, ImageAutoencoderPipeline, ImageToTensor,
)

train_dataset = ImageDataset('./data/train', transforms=ImageToTensor(32, '-11'))
config = ImageAutoencoderConfig(
    autoencoder_kwargs={'patch_size': 4, 'base_channels': 64},
    batch_size=32,
    max_steps=5000,
    ckpt_dir='./ckpt/autoencoder',
)
pipeline = ImageAutoencoderPipeline(config)
pipeline.train(train_dataset, num_epochs=10, use_amp=True)
```

## CLI

```bash
python start/image.py --task autoencoder --data ./data/images \
    --epochs 10 --batch-size 32
```

`codon.kit.train` now only keeps language sanity-check helpers;
`auto_vision_train` / `train_autoencoder` no longer exist.
