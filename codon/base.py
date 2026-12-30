import torch.nn as nn
from typing import TypeVar

from codon.mixins import (
    DiagnosticsMixin, ParameterMixin, ExecutionContextMixin, 
    TrainingUtilsMixin, SerializationMixin, FreezeMixin, 
    DeviceDtypeMixin, SnapshotMixin, TraversalMixin,
    RemoteResourceMixin, BuildMixin, SafecodeMixin, InitializationMixin
)

TBasicModel = TypeVar('TBasicModel', bound='BasicModel')


class CoreModel(nn.Module, DeviceDtypeMixin, ParameterMixin, DiagnosticsMixin):
    """Minimal PyTorch model with device, parameter and diagnostic helpers."""


class BasicModel(
    CoreModel,
    ExecutionContextMixin,
    TrainingUtilsMixin,
    SerializationMixin,
    FreezeMixin,
    SnapshotMixin,
    TraversalMixin,
    BuildMixin,
    RemoteResourceMixin,
    SafecodeMixin,
    InitializationMixin
):
    '''
    Base class for all models. 
    '''
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing: bool = False

