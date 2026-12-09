"""Custom Triton operators (standalone `exp/ops` package, no library changes).

Adopted after the proxy-real benchmark (see report section 2.9):
    chunked_linear_ce        -- fused linear + cross-entropy over token chunks
                                (only win: -29% peak at batch4, 3.5x faster at
                                the 8 GB batch-16 cliff)
    fused_swiglu             -- first_half * silu(second_half)  (~26x by itself,
                                end-to-end in the noise; reference kernel)
    fused_engram_conv        -- Engram causal conv chain + residual (2.1x by
                                itself, end-to-end neutral; custom_op wrapped)

Kept as negative-result evidence (not adopted):
    fused_rmsnorm_residual   -- Inductor already fuses x+residual into the
                                native rms_norm; this kernel is slower
    fused_clip_grad_norm_    -- torch foreach reduction is faster

Exports:
    chunked_linear_ce        -- fused linear + cross-entropy over token chunks
    fused_rmsnorm_residual   -- rmsnorm(x + residual) * weight
    fused_swiglu             -- first_half * silu(second_half)
    fused_clip_grad_norm_    -- whole-parameter gradient clipping in one pass
    fused_engram_conv        -- Engram causal conv chain + residual
"""
from .activation import fused_swiglu, swiglu_reference
from .cross_entropy import chunked_linear_ce, linear_ce_reference
from .engram_conv import engram_conv_reference, fused_engram_conv
from .grad_clip import fused_clip_grad_norm_
from .norm import fused_rmsnorm_residual, rmsnorm_residual_reference

__all__ = [
    'chunked_linear_ce',
    'linear_ce_reference',
    'fused_rmsnorm_residual',
    'rmsnorm_residual_reference',
    'fused_swiglu',
    'swiglu_reference',
    'fused_clip_grad_norm_',
    'fused_engram_conv',
    'engram_conv_reference',
]
