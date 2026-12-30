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

    def initialize(self, strategy="normal", *, std=0.02, residual_scale=None, residual_names=()):
        """Initialize each distinct parameter once. Residual names are module paths."""
        import math
        import torch

        strategies = {
            "normal": lambda w: nn.init.normal_(w, std=std),
            "transformer": lambda w: nn.init.normal_(w, std=std),
            "xavier": nn.init.xavier_uniform_,
            "kaiming": nn.init.kaiming_normal_,
            "orthogonal": nn.init.orthogonal_,
            "zero": nn.init.zeros_,
        }
        if strategy not in strategies or not math.isfinite(std) or std < 0:
            raise ValueError("Invalid initialization strategy or standard deviation")
        types = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Embedding)
        layers = {n: m for n, m in self.named_modules(remove_duplicate=False) if isinstance(m, types)}
        names = set(residual_names)
        if names - layers.keys():
            raise ValueError(f"Unknown residual projections: {names - layers.keys()}")
        if residual_scale is not None and (not names or not math.isfinite(residual_scale)):
            raise ValueError("Specify residual_names and a finite residual_scale")
        scaled = {id(layers[n].weight) for n in names}
        seen = set()
        with torch.no_grad():
            for layer in layers.values():
                weight = layer.weight
                if id(weight) not in seen:
                    seen.add(id(weight))
                    strategies[strategy](weight)
                    if id(weight) in scaled and residual_scale is not None:
                        weight.mul_(residual_scale)
                if isinstance(layer, nn.Embedding):
                    if layer.padding_idx is not None:
                        weight[layer.padding_idx].zero_()
                elif layer.bias is not None and id(layer.bias) not in seen:
                    seen.add(id(layer.bias))
                    layer.bias.zero_()
        return self
