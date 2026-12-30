import torch
import dataclasses
import math

from ._reductions import norms, values

@dataclasses.dataclass
class ModelIssues:
    model_class_name: str = 'Model'
    nan_params: list[str] = dataclasses.field(default_factory=list)
    inf_params: list[str] = dataclasses.field(default_factory=list)
    nan_grads:  list[str] = dataclasses.field(default_factory=list)
    inf_grads:  list[str] = dataclasses.field(default_factory=list)
    unused_params: list[str] = dataclasses.field(default_factory=list)

    @property
    def has_issues(self) -> bool:
        return bool(self.nan_params or self.inf_params or self.nan_grads or self.inf_grads or self.unused_params)

    def __repr__(self) -> str:
        if not self.has_issues: return f'{self.model_class_name}(Status: HEALTHY)'
        details = []
        for field in dataclasses.fields(self):
            if field.name == 'model_class_name': continue
            val = getattr(self, field.name)
            if val and isinstance(val, list):
                details.append(f'  {field.name} ({len(val)}): {val[:3]}... (total {len(val)})' if len(val) > 3 else f'  {field.name}: {val}')
        return f'{self.model_class_name}(Status: UNHEALTHY):\n' + '\n'.join(details)

@dataclasses.dataclass
class MemoryFootprint:
    parameters_bytes: int = 0
    trainable_parameters_bytes: int = 0
    buffers_bytes: int = 0
    trainable_parameters_count: int = 0
    gradients_bytes: int = 0 
    optimizer_state_bytes: int = 0
    temporary_cache_bytes: int = 0

    @property
    def total_bytes(self) -> int: return self.parameters_bytes + self.buffers_bytes

    @property
    def training_static_bytes(self) -> int:
        return (self.parameters_bytes + self.buffers_bytes + self.gradients_bytes + self.optimizer_state_bytes + self.temporary_cache_bytes)
    
    @staticmethod
    def _format_bytes(size_bytes: int) -> str:
        if size_bytes == 0: return '0 B'
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_bytes < 1024.0:
                return f'{int(size_bytes)} B' if unit == 'B' else f'{size_bytes:.2f} {unit}'
            size_bytes /= 1024.0
        return f'{size_bytes:.2f} PB'

    @property
    def human_readable_parameters(self) -> str: return self._format_bytes(self.parameters_bytes)
    @property
    def human_readable_trainable(self) -> str: return self._format_bytes(self.trainable_parameters_bytes)
    @property
    def human_readable_buffers(self) -> str: return self._format_bytes(self.buffers_bytes)
    @property
    def human_readable_total(self) -> str: return self._format_bytes(self.total_bytes)
    @property
    def human_readable_gradients(self) -> str: return self._format_bytes(self.gradients_bytes)
    @property
    def human_readable_optimizer_state(self) -> str: return self._format_bytes(self.optimizer_state_bytes)
    @property
    def human_readable_temporary_cache(self) -> str: return self._format_bytes(self.temporary_cache_bytes)
    @property
    def human_readable_training_static(self) -> str: return self._format_bytes(self.training_static_bytes)

    def __repr__(self) -> str:
        lines = [
            'MemoryFootprint:',
            f'  Parameters:  {self.human_readable_parameters} (Trainable: {self.human_readable_trainable})',
            f'  Buffers:     {self.human_readable_buffers}',
            f'  Total:       {self.human_readable_total}',
        ]
        if self.trainable_parameters_count > 0:
            lines += [
                '  <Training static estimate (Adam[W], fp32, cache=15%)>',
                f'  Gradients:   {self.human_readable_gradients}',
                f'  Optimizer:   {self.human_readable_optimizer_state}',
                f'  Temp Cache:  {self.human_readable_temporary_cache}',
                f'  Static Peak: {self.human_readable_training_static}',
            ]
        return '\n'.join(lines)

class DiagnosticsMixin:
    def __init__(self):
        super().__init__()
        self._cached_issues: ModelIssues | None = None
        self._cached_state_signature: tuple | None = None

    @property
    def state_signature(self) -> tuple:
        """Keep the public sequence of (parameter version, gradient signature) pairs."""
        return self._diagnostic_signature(for_cache=False)

    def _diagnostic_signature(self, *, for_cache):
        signature = []
        for name, param in self.named_parameters():
            grad = param.grad
            # Inference tensors have no version counter. Never reuse their reports.
            version = None if param.is_inference() else param._version
            grad_sig = (None, 0) if grad is None else (id(grad), None if grad.is_inference() else grad._version)
            if for_cache:
                if version is None or grad_sig[1] is None:
                    return None
                signature.append((name, id(param), param.requires_grad, version, grad_sig))
            else:
                signature.append((version, grad_sig))
        return tuple(signature)

    @property
    def unused_params(self) -> list[str]: return self.issue.unused_params

    @property
    def memory_footprint(self) -> MemoryFootprint:
        param_bytes = trainable_bytes = buffer_bytes = 0
        trainable_count = 0
        for p in self.parameters():
            numel, elem_size = p.numel(), p.element_size()
            param_bytes += numel * elem_size
            if p.requires_grad:
                trainable_bytes += numel * elem_size
                trainable_count += numel
        for b in self.buffers(): buffer_bytes += b.numel() * b.element_size()
        
        return MemoryFootprint(
            parameters_bytes=param_bytes, trainable_parameters_bytes=trainable_bytes,
            buffers_bytes=buffer_bytes, trainable_parameters_count=trainable_count,
            gradients_bytes=trainable_bytes, optimizer_state_bytes=trainable_count * 8,
            temporary_cache_bytes=int((param_bytes + trainable_count * 8) * 0.15),
        )
    
    @property
    def grad_norm(self) -> float:
        return math.hypot(*norms(p.grad for p in self.parameters()
                                 if p.requires_grad and p.grad is not None))

    @property
    def has_grad(self) -> bool:
        return any(p.grad is not None for p in self.parameters() if p.requires_grad)
    
    @property
    def issue(self) -> ModelIssues:
        current_signature = self._diagnostic_signature(for_cache=True)
        if (current_signature is not None and getattr(self, '_cached_issues', None) is not None
                and self._cached_state_signature == current_signature):
            return self._cached_issues
        
        issues = ModelIssues(model_class_name=type(self).__name__)
        checks = []
        has_grad = False
        for name, param in self.named_parameters():
            checks.append((name, param, issues.nan_params, issues.inf_params))
            if param.grad is not None:
                has_grad |= param.requires_grad
                checks.append((name, param.grad, issues.nan_grads, issues.inf_grads))
            elif param.requires_grad:
                issues.unused_params.append(name)
        if not has_grad:
            issues.unused_params.clear()

        # Infinity norm cannot overflow for finite real inputs. Only anomalies
        # need a second pass to distinguish NaN, Inf, or both.
        maxima = norms((t for _, t, _, _ in checks), math.inf)
        for (name, tensor, nans, infs), maximum in zip(checks, maxima):
            if not math.isfinite(maximum):
                data = values(tensor)
                if torch.isnan(data).any():
                    nans.append(name)
                if torch.isinf(data).any():
                    infs.append(name)
        self._cached_issues, self._cached_state_signature = issues, current_signature
        return issues

    def summary(self, *args, **kwargs):
        from codon.kit.inspect_model import summary
        return summary(self, *args, **kwargs)

    def profile(self, *args, **kwargs):
        from codon.kit.inspect_model import profile
        return profile(self, *args, **kwargs)

    def benchmark(self, *args, **kwargs):
        from codon.kit.inspect_model import benchmark
        return benchmark(self, *args, **kwargs)

    def estimate_memory(self, *args, **kwargs):
        from codon.kit.inspect_model import estimate_memory
        return estimate_memory(self, *args, **kwargs)

    def check_shapes(self, *args, **kwargs):
        from codon.kit.inspect_model import check_shapes
        return check_shapes(self, *args, **kwargs)

    def check_gradients(self, *args, **kwargs):
        from codon.kit.inspect_model import check_gradients
        return check_gradients(self, *args, **kwargs)
