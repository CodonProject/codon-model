import torch


def is_exporting() -> bool:
    return torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()


def is_meta(tensor) -> bool:
    """True for tensors without real storage (meta device / FakeTensor).

    Triton kernels cannot launch on these: ``torch.export`` traces with
    FakeTensors and ``torch.jit`` / ONNX export may use meta tensors. Callers
    use this to fall back to the pure-PyTorch implementation instead of
    touching ``data_ptr`` during tracing.
    """
    if tensor is None:
        return False
    if getattr(tensor, 'is_meta', False):
        return True
    try:
        from torch._subclasses.fake_tensor import FakeTensor
    except Exception:  # pragma: no cover - older/newer torch layout
        return False
    return isinstance(tensor, FakeTensor)


__all__ = [
    'is_exporting',
    'is_meta',
]
