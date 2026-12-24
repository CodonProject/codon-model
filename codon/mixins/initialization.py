import torch.nn as nn


class InitializationMixin:
    '''Shared weight initialization for models.

    Subclasses call ``self.init_weights()`` at the end of ``__init__`` after all
    their modules exist. Standard leaf modules get ``N(0, std)`` weights and zero
    biases; normalization parameters and custom module states are left untouched
    (override ``_init_weights`` for extra module types).
    '''

    def init_weights(self, std: float = 0.02) -> None:
        '''Initialise Linear / Conv / Embedding weights with ``N(0, std)``.

        Linear and Conv biases are zeroed; an Embedding's ``padding_idx`` row is
        zeroed. Tied parameters stay tied (the shared tensor is simply
        re-initialised with the same distribution).

        Args:
            std (float): Standard deviation of the normal distribution. Must be
                non-negative; ``0`` produces all-zero weights.
        '''
        if std < 0:
            raise ValueError(f'std must be non-negative, got {std}')
        self.apply(lambda module: self._init_weights(module, std=std))

    def _init_weights(self, module: nn.Module, std: float = 0.02) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
