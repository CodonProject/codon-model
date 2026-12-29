from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel

from codon.impl.ecapa_tdnn import (
    AAMSoftmax,
    ECAPAClassifier,
    ECAPATDNN,
    build_classification_head,
)
from codon.impl.whisper_tiny import WhisperTinyAudioEncoder
from codon.pipeline.audio.common import AudioPipelineBase, config_value_to_plain
from codon.pipeline.audio.config import AudioClassificationConfig
from codon.pipeline.base import split_chunk_slices, slice_batch_value


class WhisperAudioClassifier(BasicModel):
    '''Whisper-tiny audio encoder with a mean-pooled classification head.'''

    def __init__(
        self,
        encoder: torch.nn.Module,
        feature_dim: int,
        num_classes: int,
        dropout: float = 0.0,
        classifier_head: str = 'linear',
        aam_margin: float = 0.2,
        aam_scale: float = 30.0,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f'num_classes must be positive, got {num_classes}')
        self.encoder = encoder
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.dropout = nn.Dropout(float(dropout))
        self.classifier_head = str(classifier_head or 'linear').lower()
        self.classifier = build_classification_head(
            self.classifier_head, self.feature_dim, self.num_classes,
            aam_margin=aam_margin, aam_scale=aam_scale,
        )
        self.head = self.classifier
        self.needs_labels = isinstance(self.classifier, AAMSoftmax) and self.classifier.margin > 0

    def forward(self, mel: torch.Tensor, lengths: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden, _ = self.encoder(mel)
        if hidden.ndim == 3:
            if lengths is None:
                pooled = hidden.mean(dim=1)
            else:
                mask = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
                mask = mask < torch.as_tensor(lengths, device=hidden.device).long().unsqueeze(1)
                weights = mask.unsqueeze(-1).to(dtype=hidden.dtype)
                pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        elif hidden.ndim == 2:
            pooled = hidden
        else:
            raise ValueError(f'unsupported encoder output shape: {tuple(hidden.shape)}')
        pooled = self.dropout(pooled)
        if isinstance(self.classifier, AAMSoftmax):
            return self.classifier(pooled, labels if self.needs_labels else None)
        return self.classifier(pooled)


class AudioClassificationPipeline(AudioPipelineBase):
    '''Train an audio classifier with Whisper-tiny or ECAPA-TDNN encoders.'''

    def __init__(
        self,
        config: AudioClassificationConfig,
        model: Optional[torch.nn.Module] = None,
        callbacks: Optional[List[Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(config, callbacks=callbacks, seed=seed)
        num_classes = getattr(config, 'num_classes', None)
        if num_classes is None:
            raise ValueError('AudioClassificationConfig.num_classes is required')
        if int(num_classes) <= 0:
            raise ValueError(f'num_classes must be positive, got {num_classes}')
        if model is None:
            encoder_name = str(getattr(config, 'encoder', 'whisper_tiny')).lower()
            params = config_value_to_plain(getattr(config, 'encoder_kwargs', None) or {})
            if not isinstance(params, dict):
                raise TypeError('encoder_kwargs must be a mapping')
            classifier_head = getattr(config, 'classifier_head', 'linear')
            aam_margin = float(getattr(config, 'aam_margin', 0.2))
            aam_scale = float(getattr(config, 'aam_scale', 30.0))
            if encoder_name in ('whisper_tiny', 'whisper', 'whisper-tiny'):
                params.setdefault('num_mel_bins', int(config.num_mel_bins))
                encoder = WhisperTinyAudioEncoder(**params)
                if bool(getattr(config, 'pretrained', False)):
                    encoder.from_remote()
                feature_dim = getattr(config, 'feature_dim', None)
                if feature_dim is None:
                    feature_dim = int(getattr(encoder, 'model_dim', 0) or 0)
                if feature_dim <= 0:
                    raise ValueError('feature_dim could not be determined from the encoder')
                model = WhisperAudioClassifier(
                    encoder=encoder,
                    feature_dim=int(feature_dim),
                    num_classes=int(num_classes),
                    dropout=float(getattr(config, 'dropout', 0.0)),
                    classifier_head=classifier_head,
                    aam_margin=aam_margin,
                    aam_scale=aam_scale,
                )
            elif encoder_name in ('ecapa_tdnn', 'ecapa', 'ecapa-tdnn'):
                params.setdefault('in_channels', int(config.num_mel_bins))
                encoder = ECAPATDNN(**params)
                if bool(getattr(config, 'pretrained', False)):
                    encoder.from_remote()
                feature_dim = getattr(config, 'feature_dim', None)
                if feature_dim is None:
                    feature_dim = int(
                        getattr(encoder, 'embedding_dim', 0)
                        or getattr(encoder, 'feature_dim', 0)
                        or 0
                    )
                if feature_dim <= 0:
                    raise ValueError('feature_dim could not be determined from the encoder')
                model = ECAPAClassifier(
                    encoder=encoder,
                    num_classes=int(num_classes),
                    embedding_dim=int(feature_dim),
                    head=classifier_head,
                    dropout=float(getattr(config, 'dropout', 0.0)),
                    aam_margin=aam_margin,
                    aam_scale=aam_scale,
                )
            else:
                raise ValueError(
                    f'unsupported audio encoder: {config.encoder!r}; '
                    "expected 'whisper_tiny' or 'ecapa_tdnn'"
                )
        self._model = model

    def _build_optimizers(self):
        optimizer = self._make_adamw(self._model.named_parameters())
        scheduler = self._make_scheduler(optimizer)
        return {'main': optimizer}, {'main': scheduler}

    def train_step(self, batch: Any) -> Dict[str, float]:
        mel, labels = self._batch_inputs(batch)
        if labels is None:
            raise ValueError('classification batches must contain labels')
        batch_size = int(labels.shape[0])
        if batch_size == 0:
            raise ValueError('empty batch')
        if mel.shape[0] != batch_size:
            batch_size = int(mel.shape[0])
        self._model.train()
        optimizer = self._optimizers['main']
        optimizer.zero_grad(set_to_none=True)
        accum = max(1, int(getattr(self.config, 'grad_accum_steps', 1) or 1))
        slices = split_chunk_slices(batch_size, accum)
        metrics = {'loss/train': 0.0, 'acc/train': 0.0}

        for chunk in slices:
            chunk_mel = slice_batch_value(mel, chunk, batch_size)
            chunk_labels = slice_batch_value(labels, chunk, batch_size)
            weight = float(chunk.stop - chunk.start) / float(batch_size)
            if getattr(self._model, 'needs_labels', False):
                logits = self._model(chunk_mel, labels=chunk_labels)
            else:
                logits = self._model(chunk_mel)
            loss = F.cross_entropy(logits, chunk_labels)
            (loss * weight).backward()
            accuracy = (logits.argmax(dim=-1) == chunk_labels).float().mean()
            metrics['loss/train'] += float(loss.detach().item()) * weight
            metrics['acc/train'] += float(accuracy.detach().item()) * weight

        self._clip_gradients(self._model.parameters())
        optimizer.step()
        self._step_schedulers()
        self._update_ema()
        metrics['lr'] = self.current_lr
        return metrics

    def evaluate(self, dataset: Optional[Any] = None) -> Dict[str, float]:
        if dataset is None:
            return {}
        was_training = self._model.training
        self._model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total = 0
        use_ema = bool(getattr(self.config, 'eval_use_ema', True))
        with torch.no_grad(), self._ema_context(use_ema):
            for batch in self._iter_batches(dataset, shuffle=False):
                mel, labels = self._batch_inputs(batch)
                if labels is None:
                    raise ValueError('classification batches must contain labels')
                if getattr(self._model, 'needs_labels', False):
                    logits = self._model(mel, labels=labels)
                else:
                    logits = self._model(mel)
                loss = F.cross_entropy(logits, labels)
                accuracy = (logits.argmax(dim=-1) == labels).float().mean()
                count = int(labels.shape[0])
                total_loss += float(loss.detach().item()) * count
                total_acc += float(accuracy.detach().item()) * count
                total += count
        self._model.train(was_training)
        return {'loss/eval': total_loss / max(1, total), 'acc/eval': total_acc / max(1, total)}
