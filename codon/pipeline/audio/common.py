from typing import Any, List, Optional, Tuple
import torch

from codon.data.audio import collate_audio_items
from codon.pipeline.common import (
    ModelEMA,
    TaskPipelineBase,
    WarmupCosineSchedule,
    config_value_to_plain,
)


def get_batch_audio_labels(batch: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    '''Normalize a batch (AudioItem, dict, tuple/list or tensor) to (audio, labels).'''
    if isinstance(batch, dict):
        audio = batch.get('audio', batch.get('waveform', batch.get('x')))
        labels = batch.get('label', batch.get('labels', batch.get('y')))
        if audio is None:
            raise KeyError("batch dict must contain 'audio' or 'waveform'")
        return audio, labels
    if isinstance(batch, (list, tuple)):
        if len(batch) == 0:
            raise ValueError('empty batch')
        audio = batch[0]
        labels = batch[1] if len(batch) > 1 else None
        return audio, labels
    if isinstance(batch, torch.Tensor):
        return batch, None
    audio = getattr(batch, 'audio', None)
    if audio is None:
        raise ValueError(f'unsupported batch type: {type(batch).__name__}')
    labels = getattr(batch, 'label', None)
    return audio, labels


def build_audio_autoencoder(autoencoder_type: str, kwargs: Any = None):
    name = str(autoencoder_type).lower()
    params = config_value_to_plain(kwargs or {})
    if not isinstance(params, dict):
        raise TypeError('autoencoder kwargs must be a mapping')
    if name == 'dac':
        from codon.impl.dac import DAC
        return DAC(**params)
    if name in ('causal_audio_vae', 'causal-audio-vae'):
        from codon.block.vae import CausalAudioVAE
        return CausalAudioVAE(**params)
    raise ValueError(f'unsupported audio autoencoder type: {autoencoder_type!r}')


class AudioPipelineBase(TaskPipelineBase):
    '''Shared lifecycle/optimizer/EMA/checkpoint plumbing for audio pipelines.'''

    def __init__(self, config: Any, callbacks: Optional[List[Any]] = None, seed: Optional[int] = None) -> None:
        self._collate_fn = collate_audio_items
        super().__init__(config, callbacks=callbacks, seed=seed)

    def _normalize_audio(self, audio: Any, labels: Any = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        audio = audio.to(self.device, non_blocking=True).float()
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        elif audio.ndim == 1:
            audio = audio.view(1, 1, -1)
        if audio.ndim != 3:
            raise ValueError(f'Expected audio batch [B, C, T], got shape {tuple(audio.shape)}')
        if labels is not None:
            labels = labels.to(self.device, non_blocking=True).long()
            if labels.ndim > 1:
                labels = labels.reshape(-1)
        return audio, labels

    def _batch_inputs(self, batch: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        audio, labels = get_batch_audio_labels(batch)
        return self._normalize_audio(audio, labels)
