# ECAPA-TDNN Documentation

## Overview

`codon.impl.ecapa_tdnn` provides the ECAPA-TDNN speaker embedding model and its
classification helpers. The model consumes frame-level features `[B, C, T]`
(usually 80-bin log-mel features) and returns an utterance embedding
`[B, embedding_dim]`.

The architecture follows the standard ECAPA-TDNN design:

1. An initial TDNN convolution block (`ConvBlock` with `act_before_norm=True`,
   i.e. SpeechBrain's Conv1d → activation → BatchNorm order).
2. `num_blocks` SE-Res2Net blocks (`SERes2Block`) with increasing dilation,
   each performing multi-scale Res2Net channel splitting and squeeze-and-
   excitation recalibration.
3. Multi-layer feature aggregation (MFA): concatenate the outputs of the
   SE-Res2Net blocks and fuse them with a pointwise convolution.
4. Attentive statistics pooling (`AttentiveStatisticsPooling`) over time,
   returning `[B, 2 * mfa_channels]`.
5. BatchNorm and a linear projection to the embedding dimension (optionally
   L2-normalized).

All convolution stages reuse `codon.block.ConvBlock`; SE blocks live in
`codon.block.SEBlock`, SE-Res2Net blocks in `codon.block.SERes2Block`, and
attentive pooling in `codon.block.AttentiveStatisticsPooling`.

## Classes

### AAMSoftmax

Additive angular margin softmax head (also used as a plain scaled cosine head
when `margin=0`).

```python
class AAMSoftmax(BasicModel):
    def __init__(self, in_features: int, out_features: int,
                 margin: float = 0.2, scale: float = 30.0)
    def forward(self, embeddings: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> torch.Tensor
```

Both embeddings and class weights are L2-normalized. When `labels` is given
and `margin > 0`, the target angle is shifted by `margin` before scaling by
`scale`; otherwise plain scaled cosine logits are returned.

### ECAPATDNN

```python
class ECAPATDNN(BasicModel):
    def __init__(
        self,
        in_channels: int = 80,
        channels=512,
        embedding_dim: int = 192,
        num_blocks: int = 3,
        kernel_sizes: Optional[Sequence[int]] = None,
        dilations: Optional[Sequence[int]] = None,
        res2_scale: int = 8,
        se_channels: int = 128,
        attention_channels: int = 128,
        global_context: bool = True,
        groups: Optional[Sequence[int]] = None,
        dropout: float = 0.0,
        mfa_channels: Optional[int] = None,
        norm: str = 'batch',
        activation: str = 'relu',
        mask_padding: bool = True,
        normalize_embedding: bool = False,
    )
    def forward(self, x: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor
```

**Key parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `in_channels` | 80 | Input feature channels (e.g. log-mel bins) |
| `channels` | 512 | Either one width applied to all blocks, or a sequence of length `num_blocks + 2`: `[block_0, ..., block_num_blocks, mfa_channels]` (SpeechBrain's `[512, 512, 512, 512, 1536]` convention) |
| `embedding_dim` | 192 | Output embedding dimension (`feature_dim` alias) |
| `num_blocks` | 3 | Number of SE-Res2Net blocks |
| `kernel_sizes` | `[5, 3, ..., 1]` | Length `num_blocks + 2` (initial TDNN, blocks, MFA) |
| `dilations` | `[1, 2, ..., 1]` | Length `num_blocks + 2` |
| `res2_scale` | 8 | Number of Res2Net channel groups |
| `se_channels` | 128 | Target SE bottleneck width (`se_reduction = channels // se_channels`) |
| `attention_channels` | 128 | Hidden width of the attentive pooling network |
| `global_context` | True | Whether pooling attention sees mean/std context |
| `groups` | all 1 | Groups per conv stage, length `num_blocks + 2` |
| `mask_padding` | True | Zero padded frames (from `lengths`) between stages |
| `normalize_embedding` | False | L2-normalize the output embedding |

When the integer form of `channels` is used, the MFA output width defaults to
`channels * num_blocks`. Attributes include `block_channels`, `mfa_channels`,
`embedding_dim`, and `feature_dim`.

`lengths` is a `[B]` tensor of valid frame counts in `[1, T]`; it is used by
the SE blocks, attentive pooling, and (when `mask_padding=True`) to zero padded
frames between stages. Invalid shapes/values raise `ValueError`.

#### Remote checkpoints

`ECAPATDNN` declares a SpeechBrain remote resource:

```python
__remote_resource__ = {
    'repo': 'speechbrain/spkrec-ecapa-voxceleb',
    'files': ['embedding_model.ckpt'],
    'repo_type': 'model',
}
```

```python
from codon.impl import ECAPATDNN

model = ECAPATDNN()
model.from_remote()          # downloads and loads embedding_model.ckpt
```

`remap_ecapa_keys(state_dict)` converts SpeechBrain checkpoint keys (nested
`conv.conv` / `norm.norm` wrappers, `res2net_block.blocks`, `se_block.conv1/2`,
`fc.conv`, `asp_bn.norm`, `module.` and `embedding_model.` prefixes, and
checkpoints wrapped in `embedding_model` / `model` / `state_dict`) into codon
key names; `_load_remote` applies it automatically. SE/FC 3D `[*, *, 1]`
weights are squeezed to match the codon `Linear`/`SEBlock` layers.

### ECAPAClassifier

```python
class ECAPAClassifier(BasicModel):
    def __init__(self, encoder: nn.Module, num_classes: int,
                 embedding_dim: Optional[int] = None,
                 head: str = 'linear', dropout: float = 0.0,
                 aam_margin: float = 0.2, aam_scale: float = 30.0,
                 normalize_embedding: bool = False)
    def forward(self, mel, lengths=None, labels=None) -> torch.Tensor
```

Wraps an encoder (usually `ECAPATDNN`) and a classification head. `head` can
be `'linear'`, `'cosine'` (scaled cosine, margin-free) or `'aam'`
(AAM-Softmax). `needs_labels` is `True` when the head needs labels to apply
the angular margin; callers should pass `labels=` in that case.

### Other helpers

- `ECAPA_TDNN` — alias for `ECAPATDNN`.
- `build_classification_head(head, feature_dim, num_classes, aam_margin=0.2, aam_scale=30.0)`
  — builds `nn.Linear`, cosine `AAMSoftmax(margin=0)` or AAM-Softmax head.
- `remap_ecapa_keys(state_dict)` — see above.

## Usage

```python
import torch
from codon.impl import ECAPATDNN, ECAPAClassifier

model = ECAPATDNN(
    in_channels=80,
    channels=[256, 256, 256, 256, 768],
    embedding_dim=192,
    num_blocks=3,
    res2_scale=8,
    se_channels=64,
)
x = torch.randn(4, 80, 300)
lengths = torch.tensor([300, 280, 250, 300])
embeddings = model(x, lengths=lengths)          # [4, 192]

# Pretrained SpeechBrain weights:
# model.from_remote()

classifier = ECAPAClassifier(model, num_classes=100, head='aam')
labels = torch.randint(0, 100, (4,))
logits = classifier(x, lengths=lengths, labels=labels)   # [4, 100]
```

## Audio classification pipeline

`AudioClassificationPipeline` supports `encoder='ecapa_tdnn'` (aliases
`'ecapa'`, `'ecapa-tdnn'`) in addition to Whisper-tiny:

```python
from codon.data.audio import AudioDataset, AudioToWaveform, WaveformToMel
from codon.pipeline.audio import AudioClassificationConfig, AudioClassificationPipeline

dataset = AudioDataset('./data/train', sample_rate=16000, transforms=[
    AudioToWaveform(sample_rate=16000, duration=30.0),
    WaveformToMel(num_mel_bins=80, sample_rate=16000, max_frames=3000),
])
config = AudioClassificationConfig(
    encoder='ecapa_tdnn',
    encoder_kwargs={
        'in_channels': 80,
        'channels': [256, 256, 256, 256, 768],
        'embedding_dim': 192,
        'num_blocks': 3,
    },
    num_classes=len(dataset.classes),
    classifier_head='aam',       # 'linear' | 'cosine' | 'aam'
    aam_margin=0.2,
    aam_scale=30.0,
    batch_size=32,
    ckpt_dir='./ckpt/ecapa_cls',
)
pipeline = AudioClassificationPipeline(config)
pipeline.train(dataset, num_epochs=10)
```

CLI equivalent:

```bash
python start/audio.py --task classification --data ./data/speech \
    --encoder ecapa_tdnn \
    --encoder-kwargs '{"channels":[256,256,256,256,768],"embedding_dim":192}' \
    --classifier-head aam --num-classes 100 --epochs 10
```

See [Training Pipelines](../pipeline.md#音频训练管线-audio-pipelines) for the
data layout, audio preprocessing, CLI options and checkpoint/EMA behavior.
