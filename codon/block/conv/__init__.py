'''Convolution building blocks, split at mechanism granularity out of the monolithic codon/block/conv.py.

``from codon.block.conv import X`` and ``from codon.block import X`` stay backwards compatible.
'''
from .block import ConvBlock
from .causal import (
    CausalConv,
    CausalConvState,
    CausalConvTranspose,
    CausalConvTransposeState,
    calculate_causal_layer,
)
from .depthwise import DepthwiseSeparableConv
from .residual import ResBasicBlock
from .se import SEBlock
from .seres2 import SERes2Block, SERes2NetBlock

__all__ = [
    'ConvBlock',
    'CausalConv',
    'CausalConvState',
    'CausalConvTranspose',
    'CausalConvTransposeState',
    'calculate_causal_layer',
    'DepthwiseSeparableConv',
    'ResBasicBlock',
    'SEBlock',
    'SERes2Block',
    'SERes2NetBlock',
]
