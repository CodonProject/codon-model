from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.impl import ConvNeXt, DINOv3ViT, MobileNetV3, ResNet
from codon.pipeline.image.common import (
    ImagePipelineBase,
    config_value_to_plain,
    get_batch_images_labels,
)
from codon.pipeline.image.config import ImageClassificationConfig


def _extract_backbone_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    '''Extract a [B, D] global feature from a vision backbone.'''
    forward_features = getattr(backbone, 'forward_features', None)
    if callable(forward_features):
        output = forward_features(images)
        if isinstance(output, dict):
            for key in ('x_norm_clstoken', 'x_cls', 'cls_token', 'pooled'):
                if key in output:
                    features = output[key]
                    break
            else:
                features = output.get('x_norm_patchtokens')
                if features is None:
                    raise ValueError(
                        f'{type(backbone).__name__}.forward_features returned a dict without '
                        'x_norm_clstoken / x_norm_patchtokens'
                    )
                features = features.mean(dim=1)
        else:
            features = output
    else:
        features = backbone(images)
    if isinstance(features, (tuple, list)):
        features = features[0]
    if not torch.is_tensor(features):
        raise TypeError(f'{type(backbone).__name__} returned unsupported feature type {type(features).__name__}')
    if features.ndim > 2:
        features = features.flatten(2).mean(dim=-1)
    return features


def build_vision_backbone(config: ImageClassificationConfig) -> tuple[nn.Module, int]:
    '''Build the requested vision backbone and return (backbone, feature_dim).'''
    name = str(getattr(config, 'backbone', 'resnet')).lower()
    kwargs: Dict[str, Any] = dict(config_value_to_plain(getattr(config, 'backbone_kwargs', {}) or {}))
    image_size = int(getattr(config, 'image_size', 224))
    if name in ('resnet', 'resnet18', 'resnet34'):
        kwargs.setdefault('in_channels', 3)
        kwargs.setdefault('layers', [3, 4, 6, 3] if name != 'resnet18' else [2, 2, 2, 2])
        kwargs.setdefault('base_channels', 64)
        kwargs['include_top'] = False
        kwargs.pop('num_classes', None)
        backbone = ResNet(**kwargs)
        in_channels = int(kwargs.get('in_channels', 3))
    elif name in ('convnext', 'convnextv2'):
        if not any(key in kwargs for key in ('variant', 'depths', 'dims')):
            kwargs['variant'] = 'tiny'
        kwargs.setdefault('in_channels', 3)
        backbone = ConvNeXt(**kwargs)
        in_channels = int(kwargs.get('in_channels', 3))
    elif name in ('mobilenetv3', 'mobilenet_v3', 'mobilenet'):
        in_channels = kwargs.pop('in_channels', 3)
        if int(in_channels) != 3:
            raise ValueError('MobileNetV3 only supports in_channels=3')
        backbone = MobileNetV3(
            backend=kwargs.pop('backend', 'large'),
            act=kwargs.pop('act', nn.Hardswish),
            return_features=kwargs.pop('return_features', False),
        )
        if kwargs:
            raise TypeError(f'Unsupported MobileNetV3 backbone kwargs: {sorted(kwargs)}')
        in_channels = 3
    elif name in ('dinov3', 'dinov3_vit', 'dinov3vit', 'vit'):
        kwargs.setdefault('in_channels', 3)
        kwargs.setdefault('img_size', image_size)
        if 'variant' not in kwargs and 'embed_dim' not in kwargs and 'depth' not in kwargs:
            kwargs['variant'] = 'base'
        backbone = DINOv3ViT(**kwargs)
        in_channels = int(kwargs.get('in_channels', 3))
    else:
        raise ValueError(f'Unsupported classification backbone: {name!r}')

    if getattr(config, 'feature_dim', None) is not None:
        feature_dim = int(config.feature_dim)
    else:
        backbone.eval()
        with torch.no_grad():
            probe_size = image_size
            patch_size = getattr(backbone, 'patch_size', None)
            if name in ('dinov3', 'dinov3_vit', 'dinov3vit', 'vit') and patch_size:
                patch_size = int(patch_size) if isinstance(patch_size, int) else int(patch_size[0])
                probe_size = max(patch_size, ((image_size + patch_size - 1) // patch_size) * patch_size)
            dummy = torch.zeros(1, in_channels, probe_size, probe_size, device=next(backbone.parameters()).device)
            feature_dim = int(_extract_backbone_features(backbone, dummy).shape[-1])
        backbone.train()
    return backbone, feature_dim


class VisionClassifier(nn.Module):
    '''Image classifier wrapping a codon vision backbone with a linear classification head.'''

    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        self.head = nn.Linear(self.feature_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = _extract_backbone_features(self.backbone, x)
        features = self.dropout(features)
        return self.head(features)


def build_vision_classifier(config: ImageClassificationConfig) -> VisionClassifier:
    if config.num_classes is None:
        raise ValueError('num_classes is required (pass num_classes or infer it from the dataset classes)')
    backbone, feature_dim = build_vision_backbone(config)
    return VisionClassifier(backbone, feature_dim, int(config.num_classes), dropout=float(config.dropout))


class ImageClassificationPipeline(ImagePipelineBase):
    '''Image classification training pipeline.'''

    def __init__(
        self,
        config: ImageClassificationConfig,
        model: Optional[VisionClassifier] = None,
        callbacks: Optional[list] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(config, callbacks=callbacks, seed=seed)
        self._model = model if model is not None else build_vision_classifier(config)

    def _build_optimizers(self):
        optimizer = self._make_adamw(self._model.named_parameters())
        scheduler = self._make_scheduler(optimizer)
        schedulers = {'main': scheduler} if scheduler is not None else {}
        return {'main': optimizer}, schedulers

    def _zero_grad(self) -> None:
        for optimizer in self._optimizers.values():
            optimizer.zero_grad(set_to_none=True)

    def train_step(self, batch: Any) -> Dict[str, float]:
        images, labels = get_batch_images_labels(batch)
        if labels is None:
            raise ValueError('classification batches must provide labels')
        images = images.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True).long()
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if labels.ndim > 1:
            labels = labels.reshape(-1)
        batch_size = images.shape[0]
        if batch_size == 0:
            raise ValueError('empty batch')
        accum = max(1, int(getattr(self.config, 'grad_accum_steps', 1) or 1))
        chunk = max(1, (batch_size + accum - 1) // accum)

        optimizer = self._optimizers['main']
        optimizer.zero_grad(set_to_none=True)
        self._model.train()
        torch_loss = 0.0
        correct = 0
        total = 0
        for start in range(0, batch_size, chunk):
            end = min(batch_size, start + chunk)
            logits = self.model(images[start:end])
            targets = labels[start:end]
            loss_sum = F.cross_entropy(logits, targets, reduction='sum')
            (loss_sum / batch_size).backward()
            torch_loss += float(loss_sum.detach().item())
            correct += int((logits.detach().argmax(dim=1) == targets).sum().item())
            total += int(targets.numel())

        self._clip_gradients(self._model.parameters())
        optimizer.step()
        self._step_schedulers()
        self._update_ema()

        return {
            'loss/train': torch_loss / max(1, batch_size),
            'acc/train': correct / max(1, total),
            'lr': self.current_lr,
        }

    def evaluate(self, dataset: Optional[Any] = None) -> Dict[str, float]:
        if dataset is None:
            return {}
        self._model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        use_ema = bool(getattr(self.config, 'eval_use_ema', True))
        with self._ema_context(use_ema), torch.no_grad():
            for batch in self._iter_batches(dataset, shuffle=False):
                images, labels = get_batch_images_labels(batch)
                if labels is None:
                    raise ValueError('classification eval batches must provide labels')
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True).long()
                if images.ndim == 3:
                    images = images.unsqueeze(0)
                if labels.ndim > 1:
                    labels = labels.reshape(-1)
                logits = self.model(images)
                loss_sum = F.cross_entropy(logits, labels, reduction='sum')
                total_loss += float(loss_sum.detach().item())
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                total += int(labels.numel())
        self._model.train()
        return {
            'loss/eval': total_loss / max(1, total),
            'acc/eval': correct / max(1, total),
        }
