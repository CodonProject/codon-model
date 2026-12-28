"""Optional CUDA kernels with a scoped switch for reference checks."""
import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from codon.ops.meta import is_exporting, is_meta

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

_DEFAULT = frozenset(("norm", "sphere", "upsample"))
_ALL = _DEFAULT | {"conv", "attention", "residual"}
_active = ContextVar("audio_kernels", default=_DEFAULT)


@contextmanager
def audio_kernels(*names):
    """Temporarily select kernels. No names means the PyTorch reference path."""
    requested = frozenset(names)
    if requested - _ALL:
        raise ValueError(f"Unknown audio kernels: {requested - _ALL}")
    token = _active.set(requested)
    try:
        yield
    finally:
        _active.reset(token)


def eligible(x, name):
    return (triton is not None and x.is_cuda and not torch.compiler.is_compiling()
            and name in _active.get() and torch.version.cuda is not None
            and torch.cuda.get_device_capability(x.device)[0] >= 8 and x.dtype in (torch.float32, torch.bfloat16)
            and x.numel() > 0 and not is_exporting() and not is_meta(x)
            and os.getenv("CODON_DISABLE_AUDIO_TRITON") != "1")

