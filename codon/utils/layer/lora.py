from codon.block import BasicLoRA
import torch.nn as nn
from codon.base import BasicModel

from typing import Union, Optional


def inject(
    model: Union[nn.Module, BasicModel],
    layer: Optional[Union[str, list[str]]] = None
):
    layer = layer if layer is not None else 'linear'
    if isinstance(layer, str): layer = [layer]
    