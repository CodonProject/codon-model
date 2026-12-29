"""Keep lightweight helpers independent of tokenizer and media dependencies."""
from typing import TYPE_CHECKING

from codon._lazy import lazy_exports as _lazy_exports
from .safecode import safecode

if TYPE_CHECKING:
    from .seed import seed_everything, create_generator, get_seed
    from .info import get_system_info
    from .tokens import PackedTokenizer
    from .media import (
        UnsupportedModalityError,
        load_image,
        load_mel,
        modal_config,
        model_modalities,
        has_media,
        has_video_frames,
        normalize_messages,
    )

__all__ = [
    "safecode", "seed_everything", "create_generator", "get_seed", "get_system_info",
    "PackedTokenizer", "UnsupportedModalityError", "load_image", "load_mel",
    "modal_config", "model_modalities", "has_media", "has_video_frames", "normalize_messages",
]

__getattr__, __dir__ = _lazy_exports(
    globals(),
    {
        ".seed": ("seed_everything", "create_generator", "get_seed"),
        ".info": ("get_system_info",),
        ".tokens": ("PackedTokenizer",),
        ".media": (
            "UnsupportedModalityError", "load_image", "load_mel", "modal_config",
            "model_modalities", "has_media", "has_video_frames", "normalize_messages",
        ),
    },
)
