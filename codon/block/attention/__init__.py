# Attention package: split at mechanism granularity out of the monolithic codon/block/attention.py.
# This round only pure MHA (mha.py) was extracted; MLA/HCA/CSA/KEV stay in _legacy.py for now,
# keeping `from codon.block.attention import X` backwards compatible.
from codon.block.attention.mha import MultiHeadAttention
from codon.block.attention.base import BasicAttention, BasicLinearAttention
from codon.block.attention.gdn import GatedDeltaAttention
from codon.block.attention.kda import KimiDeltaAttention
from codon.block.attention._legacy import (
    MultiHeadAttentionLegacy,
    MultiHeadAttentionKEV
)
from codon.ops import (
    AttentionOutput,
    apply_attention
)

__all__ = [
    'BasicAttention',
    'BasicLinearAttention',
    'GatedDeltaAttention',
    'KimiDeltaAttention',
    'MultiHeadAttention',
    'MultiHeadAttentionLegacy',
    'MultiHeadAttentionKEV',
    'AttentionOutput',
    'apply_attention'
]
