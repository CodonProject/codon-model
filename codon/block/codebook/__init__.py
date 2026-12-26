'''Codebook / quantization building blocks, split at mechanism granularity out of the
monolithic codon/block/codebook.py.

``from codon.block.codebook import X`` and ``from codon.block import X`` provide the
public names.
'''
from .lookup_free import LookupFreeQuantization, LookupFreeQuantizationOutput
from .vector import VectorQuantize

__all__ = [
    'LookupFreeQuantization',
    'LookupFreeQuantizationOutput',
    'VectorQuantize',
]
