"""Optional audio acceleration. Use with audio_kernels() to force eager operations."""
from ._dispatch import audio_kernels
from .attention import try_short_attention
from .causal_conv import try_pack, try_short_conv
from .channel_norm import try_channel_norm
from .residual import add_layernorm
from .sphere import project_sphere

__all__ = ["audio_kernels", "try_short_attention", "try_pack", "try_short_conv",
           "try_channel_norm", "add_layernorm", "project_sphere"]
