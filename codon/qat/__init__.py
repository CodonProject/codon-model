'''
QAT / 量化工具箱：INT8（W8A8）与 INT4 权重（W4A8，INT8 激活）。

三个层次，从底层到上层：

- `codon.qat.int8` / `codon.qat.int4`：Triton kernel 与量化辅助
  （`quantize_per_token` / `quantize_per_channel` / `dequantize` / `int8_gemm` /
  `pack_int4` / `unpack_int4` / `quantize_weight_int4` / `int4_gemm` / `w8a8_linear`），
  不依赖任何 `nn.Module`；
- `codon.qat.int8_linear` / `codon.qat.int4_linear`：`Int8Linear` / `Int4Linear`
  （QAT 线性层，STE 反向）与几个融合 matmul（pairwise gate/up 融合、冻结快路径）；
- `codon.qat.policy`：`QATPolicy`（`bits=8|4`）与 `apply_qat*` / `qat_summary`，
  负责「哪些层量化、怎么替换、替换后统计」。

用法：

    from codon.qat import QATPolicy, apply_qat_by_name, qat_summary

    apply_qat_by_name(model, QATPolicy.ffn(bits=4))   # W4A8，只量化 FFN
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
