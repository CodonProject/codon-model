'''
QAT / quantisation toolbox: INT8 (W8A8) and INT4 weights (W4A8, INT8 activations).

Three layers, bottom to top:

- `codon.qat.int8` / `codon.qat.int4`: Triton kernels and quantisation helpers,
  (`quantize_per_token` / `quantize_per_channel` / `dequantize` / `int8_gemm` /
  `pack_int4` / `unpack_int4` / `quantize_weight_int4` / `int4_gemm` / `w8a8_linear`),
  with no `nn.Module` dependency;
- `codon.qat.int8_linear` / `codon.qat.int4_linear`:`Int8Linear` / `Int4Linear`
  (QAT linear layers with STE backward) and a few fused matmuls (pairwise gate/up fusion, frozen fast path);
- `codon.qat.policy`: `QATPolicy` (`bits=8|4`) plus `apply_qat*` / `qat_summary`,
  deciding which layers to quantise, how to replace them, and reporting coverage.

Usage:

    from codon.qat import QATPolicy, apply_qat_by_name, qat_summary

    apply_qat_by_name(model, QATPolicy.ffn(bits=4))   # W4A8, quantise FFN only
    print(qat_summary(model))
'''

from .int4 import (
    INT4_MAX,
    dequantize_int4,
    int4_gemm,
    pack_int4,
    quantize_weight_int4,
    unpack_int4,
    w4a8_linear,
)
from .int4_linear import (
    Int4Linear,
    export_int4_weight,
    fused_gate_up_int4,
    int4_fast_path_enabled,
    int4_pair_enabled,
)
from .int8 import (
    HAS_TRITON,
    dequantize,
    int8_gemm,
    quantize_per_channel,
    quantize_per_token,
    w8a8_linear,
)
from .int8_linear import (
    Int8Linear,
    export_int8_weight,
    fused_gate_up,
    int8_fast_path_enabled,
    int8_pair_enabled,
)
from .policy import (
    QATPolicy,
    apply_int4_qat_by_name,
    apply_int8_qat,
    apply_int8_qat_by_name,
    apply_qat,
    apply_qat_by_name,
    qat_summary,
)

__all__ = [
    # kernels / quant helpers (int8)
    'HAS_TRITON',
    'dequantize',
    'int8_gemm',
    'quantize_per_channel',
    'quantize_per_token',
    'w8a8_linear',
    # kernels / quant helpers (int4)
    'INT4_MAX',
    'dequantize_int4',
    'int4_gemm',
    'pack_int4',
    'quantize_weight_int4',
    'unpack_int4',
    'w4a8_linear',
    # layers
    'Int8Linear',
    'Int4Linear',
    'export_int8_weight',
    'export_int4_weight',
    'fused_gate_up',
    'fused_gate_up_int4',
    'int4_fast_path_enabled',
    'int4_pair_enabled',
    'int8_fast_path_enabled',
    'int8_pair_enabled',
    # policy
    'QATPolicy',
    'apply_int4_qat_by_name',
    'apply_int8_qat',
    'apply_int8_qat_by_name',
    'apply_qat',
    'apply_qat_by_name',
    'qat_summary',
]
