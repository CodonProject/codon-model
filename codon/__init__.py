"""Public modeling API. Heavy dependencies are resolved on first use."""

import copy
import math
import os
import sys
import time

from ._lazy import lazy_exports as _lazy_exports

from typing import (
    List,
    Dict,
    Tuple,
    Set,
    Optional,
    Any,
    Union,
    Callable,
    Generator,
    Iterable,
    Iterator,
    TypeVar,
    Type,
    Literal,
    Sequence,
    TYPE_CHECKING,
)
from dataclasses import dataclass, field

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import numba
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from . import optim
    from .base import BasicModel, CoreModel
    from .optim.base import BasicOptimizer
    from .config import BasicConfig
    from .pipeline.base import BasicPipeline
    from .loss.base import BasicLoss

__getattr__, __dir__ = _lazy_exports(
    globals(),
    {
        ".base": ("BasicModel", "CoreModel"),
        ".optim.base": ("BasicOptimizer",),
        ".config": ("BasicConfig",),
        ".pipeline.base": ("BasicPipeline",),
        ".loss.base": ("BasicLoss",),
    },
    {
        "np": "numpy",
        "pd": "pandas",
        "numba": "numba",
        "torch": "torch",
        "nn": "torch.nn",
        "F": "torch.nn.functional",
        "optim": ".optim",
        "pipeline": ".pipeline",
        "loss": ".loss",
        "block": ".block",
        "ops": ".ops",
        "mixins": ".mixins",
        "utils": ".utils",
    },
)

__version__ = "0.1.2a3"

__seed__: int | None = None

__all__ = [
    # System
    "os",
    "sys",
    "copy",
    "time",
    # Builtin & Math
    "math",
    "pd",
    "np",
    "numba",
    # PyTorch
    "torch",
    "optim",
    "nn",
    "F",
    # Typing
    "List",
    "Dict",
    "Tuple",
    "Set",
    "Optional",
    "Any",
    "Union",
    "Callable",
    "Generator",
    "Iterable",
    "Iterator",
    "TypeVar",
    "Type",
    "Literal",
    "Sequence",
    "TYPE_CHECKING",
    # Dataclass
    "dataclass",
    "field",
    # Base
    "BasicModel",
    "CoreModel",
    "BasicLoss",
    "BasicOptimizer",
    "BasicConfig",
    "BasicPipeline",
    # Meta
    "__version__",
    "__seed__",
]
