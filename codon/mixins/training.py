import torch
import torch.nn as nn
from typing import Callable, Any, Optional, List, Dict, Union
from dataclasses import dataclass
from codon.mixins._types import TModule


@dataclass
class OptimizerGroups:
    standard: List[Dict[str, Any]]
    muon: List[Dict[str, Any]]
    adamw: List[Dict[str, Any]]


class TrainingUtilsMixin:
    _grad_norm_ema: Optional[float] = None
    _ema_decay: float = 0.99

    def clip_grad_norm(
        self,
        max_norm: Union[float, str],
        norm_type: float = 2.0,
        auto_multiplier: float = 2.0
    ) -> float:
        if isinstance(max_norm, str) and max_norm.lower() == 'auto':
            params = list(self.trainable_params)
            # Compute the norm once; the previous implementation ran
            # clip_grad_norm_(inf) (a full norm pass + an extra scale pass)
            # and then recomputed the norm for the adaptive threshold.
            grads = [p.grad for p in params if p.grad is not None]
            total_norm = torch.nn.utils.get_total_norm(grads, norm_type=norm_type)
            norm_value = total_norm.item()
            ema = getattr(self, '_grad_norm_ema', None)
            if ema is None:
                ema = norm_value
            if norm_value < 1000:
                ema = self._ema_decay * ema + (1 - self._ema_decay) * norm_value
            self._grad_norm_ema = ema

            adaptive_threshold = ema * auto_multiplier
            if adaptive_threshold < 1e-8:
                adaptive_threshold = 1.0
            torch.nn.utils.clip_grads_with_norm_(params, adaptive_threshold, total_norm)
            return total_norm

        return torch.nn.utils.clip_grad_norm_(
            self.trainable_params, max_norm, norm_type=norm_type
        )

    def tie_weights(self: TModule, source_module_path: str, target_module_path: str) -> TModule:
        modules = dict(self.named_modules())
        src, tgt = modules.get(source_module_path), modules.get(target_module_path)
        if not src or not tgt: raise ValueError(f'Modules not found.')
        
        from codon.block.lora import BasicLoRA
        if isinstance(src, BasicLoRA): src = src.original_layer
        if isinstance(tgt, BasicLoRA): tgt = tgt.original_layer

        if hasattr(src, 'weight') and hasattr(tgt, 'weight'):
            tgt.weight = src.weight
            if hasattr(src, 'bias') and hasattr(tgt, 'bias') and tgt.bias is not None: 
                tgt.bias = src.bias
        else: 
            raise AttributeError('Missing \'weight\' attribute.')
        return self
    
    def set_checkpoint(self: TModule, value: bool) -> TModule:
        value = bool(value)
        self.gradient_checkpointing = value
        for model in self.modules():
            if model is self:
                continue
            if hasattr(model, 'gradient_checkpointing'):
                model.gradient_checkpointing = value
            # Legacy attribute used by MotifA1's constructor argument.
            if 'grad_checkpointing' in getattr(model, '__dict__', {}):
                model.grad_checkpointing = value
        return self

    def checkpoint(self, function: Callable, *args, **kwargs) -> Any:
        if not (getattr(self, 'gradient_checkpointing', False) and torch.is_grad_enabled()):
            return function(*args, **kwargs)
        # ONNX/JIT tracing cannot replay the recomputation; run eagerly there.
        try:
            from codon.ops.meta import is_exporting
            if is_exporting():
                return function(*args, **kwargs)
        except Exception:
            pass
        return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=False, **kwargs)
