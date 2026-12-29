from typing import Any, List, Optional, Tuple
import torch
import torch.nn.functional as F
import numpy as np

from codon.data.image import collate_image_items
from codon.pipeline.common import (
    ModelEMA,
    TaskPipelineBase,
    WarmupCosineSchedule,
    config_value_to_plain,
)


class ImageToTensor:
    '''Convert PIL images / HWC arrays / tensors to a contiguous float tensor image.'''

    def __init__(self, image_size: Optional[int] = None, value_range: str = '01') -> None:
        if value_range not in ('01', '-11'):
            raise ValueError(f"value_range must be '01' or '-11', got {value_range!r}")
        self.image_size = image_size
        self.value_range = value_range

    def __call__(self, image):
        if isinstance(image, torch.Tensor):
            tensor = image.detach().float()
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            elif tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            elif tensor.ndim == 4:
                return torch.stack([self._one(t) for t in tensor], dim=0)
            else:
                raise ValueError(f'Unsupported image tensor shape: {tuple(tensor.shape)}')
        else:
            if hasattr(image, 'convert'):
                image = image.convert('RGB')
            array = np.asarray(image, dtype='float32')
            if array.ndim == 2:
                array = array[..., None]
            if array.ndim != 3:
                raise ValueError(f'Unsupported image array shape: {array.shape}')
            tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()) / 255.0
        return self._one(tensor)

    def _one(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 3:
            raise ValueError(f'Expected a [C, H, W] image tensor, got shape {tuple(tensor.shape)}')
        if self.image_size is not None:
            height, width = tensor.shape[-2:]
            if height != self.image_size or width != self.image_size:
                tensor = F.interpolate(
                    tensor.unsqueeze(0),
                    size=(self.image_size, self.image_size),
                    mode='bilinear',
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
        if self.value_range == '-11':
            tensor = tensor * 2.0 - 1.0
        return tensor


def image_target_range(value_range: str) -> Tuple[float, float]:
    if value_range == '-11':
        return -1.0, 1.0
    if value_range == '01':
        return 0.0, 1.0
    raise ValueError(f"value_range must be '01' or '-11', got {value_range!r}")


def get_batch_images_labels(batch: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    '''Normalize a batch (dataclass image item, dict, tuple/list, or image tensor) to (images, labels).'''
    if isinstance(batch, dict):
        images = batch.get('image', batch.get('images'))
        labels = batch.get('label', batch.get('labels', batch.get('y')))
        if images is None:
            raise KeyError("batch dict must contain 'image' or 'images'")
        return images, labels
    if isinstance(batch, (list, tuple)):
        if len(batch) == 0:
            raise ValueError('empty batch')
        images = batch[0]
        labels = batch[1] if len(batch) > 1 else None
        return images, labels
    if isinstance(batch, torch.Tensor):
        return batch, None
    images = getattr(batch, 'image', None)
    if images is None:
        raise ValueError(f'unsupported batch type: {type(batch).__name__}')
    labels = getattr(batch, 'label', None)
    return images, labels


def build_autoencoder_model(autoencoder_type: str, kwargs: Any = None):
    name = str(autoencoder_type).lower()
    params = config_value_to_plain(kwargs or {})
    if not isinstance(params, dict):
        raise TypeError('autoencoder kwargs must be a mapping')
    if name in ('motif_v1', 'motifv1', 'motif'):
        from codon.motif.motif_v1 import MotifV1
        return MotifV1(**params)
    raise ValueError(f'unsupported autoencoder type: {autoencoder_type!r}')


class ImagePipelineBase(TaskPipelineBase):
    '''Shared lifecycle/optimizer/EMA/checkpoint plumbing for image pipelines.'''

    def __init__(self, config: Any, callbacks: Optional[List[Any]] = None, seed: Optional[int] = None) -> None:
        self._collate_fn = collate_image_items
        super().__init__(config, callbacks=callbacks, seed=seed)
