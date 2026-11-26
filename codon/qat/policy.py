'''
QAT（量化感知训练）策略：决定哪些 `nn.Linear` 换成 `Int8Linear` / `Int4Linear`。

- `QATPolicy`：按模块**全路径**选择（`include` / `exclude`，路由器强制跳过），
  `bits` 决定权重位宽（8 → W8A8，4 → W4A8）；
- `apply_qat_by_name(module, policy)`：按 policy 原地替换，替换过程不消耗全局 RNG；
  `apply_int8_qat_by_name` 是它的旧名字（等价）；
- `apply_qat(module, skip_keys, bits)`：老接口，只看叶子名，跳过含 `skip_keys` 与 `gate` 的层；
- `qat_summary(module)`：统计量化覆盖情况（层数 / 参数占比 / 前几个路径）。

`Int8Linear` / `Int4Linear` 本体与快路径启发式在 `codon.qat.int8_linear` /
`codon.qat.int4_linear`，融合 GEMM 在 `codon.qat.int8` / `codon.qat.int4`。
'''

import torch
import torch.nn as nn

from dataclasses import dataclass
from typing import Tuple

from .int4_linear import Int4Linear
from .int8_linear import Int8Linear

__all__ = [
    'QATPolicy',
    'apply_qat',
    'apply_qat_by_name',
    'apply_int4_qat_by_name',
    'apply_int8_qat',
    'apply_int8_qat_by_name',
    'qat_summary',
]

#: `bits` → 使用的层类型。两条路径的 API 完全对称，只是位宽/误差不同。
_LAYER_BY_BITS = {8: Int8Linear, 4: Int4Linear}


@dataclass
class QATPolicy:
    '''
    按**模块路径**决定哪些 `nn.Linear` 量化。

    默认策略「只量化 FFN，其余保持 bf16」：

    - `include=('ffn',)`：命中 `...ffn...` 路径的线性层才量化（专家 FFN / dense FFN）；
    - `exclude`：注意力投影、embedding/head、norm、value-residual 门、HC 混合参数一律保持 bf16；
    - 叶子名是 `gate` / `router` 的一律跳过（MoE 路由器必须高精度，否则 top-k 会被量化噪声打乱）。

    需要更激进的配置时传 `include=('ffn', 'attn')` 这类组合；想全量化就 `include=('',)`。
    '''

    include: Tuple[str, ...] = ('ffn',)
    exclude: Tuple[str, ...] = (
        'attn',
        'attention',
        'router',
        'embed',
        'head',
        'norm',
        'v_res',
        'hc_',
        'lm_head',
    )
    save_int8_activations: bool = False
    # 强制走量化 GEMM，忽略窄层启发式（测试 / 对照用）。`bits=4` 时等价于 `force_int4`。
    force_int8: bool = False
    #: 权重位宽：8 → `Int8Linear`（W8A8），4 → `Int4Linear`（W4A8）。
    bits: int = 8
    #: `bits=4` 时的权重 scale 粒度：None 为 per-channel，给 G 则每 G 个 K 一个 scale。
    #: `bits=8` 时忽略（int8 一直用 per-channel）。
    int4_group_size: int = None

    def __post_init__(self):
        if self.bits not in _LAYER_BY_BITS:
            raise ValueError(f'QATPolicy.bits 只支持 4 或 8，得到 {self.bits}')

    @classmethod
    def ffn(cls, save_int8_activations: bool = False,
            force_int8: bool = False, bits: int = 8,
            int4_group_size: int = None) -> 'QATPolicy':
        '''只量化 FFN（专家 FFN / dense FFN）。默认策略，通常也是精度最划算的。'''
        return cls(save_int8_activations=save_int8_activations, force_int8=force_int8,
                   bits=bits, int4_group_size=int4_group_size)

    @classmethod
    def attention(cls, save_int8_activations: bool = False,
                  force_int8: bool = False, bits: int = 8,
                  int4_group_size: int = None) -> 'QATPolicy':
        '''
        只量化注意力投影（`q_proj` / `k_proj` / `v_proj` / `o_proj`）。

        QK-norm、RoPE、输出门（`g_proj` 走 sigmoid）、KV cache 都保持高精度：
        门控和 softmax 前的归一化对量化噪声最敏感，收益却最小。
        '''
        return cls(
            include=('attn', 'attention'),
            exclude=('router', 'g_proj', 'embed', 'head', 'norm', 'v_res', 'hc_', 'lm_head'),
            save_int8_activations=save_int8_activations,
            force_int8=force_int8,
            bits=bits,
            int4_group_size=int4_group_size,
        )

    @classmethod
    def ffn_and_attention(cls, save_int8_activations: bool = False,
                          force_int8: bool = False, bits: int = 8,
                          int4_group_size: int = None) -> 'QATPolicy':
        '''FFN + 注意力投影都量化（KV/QK-norm/门控/embedding 仍保持高精度）。'''
        return cls(
            include=('ffn', 'attn', 'attention'),
            exclude=('router', 'g_proj', 'embed', 'head', 'norm', 'v_res', 'hc_', 'lm_head'),
            save_int8_activations=save_int8_activations,
            force_int8=force_int8,
            bits=bits,
            int4_group_size=int4_group_size,
        )

    @classmethod
    def full(cls, save_int8_activations: bool = False,
             force_int8: bool = False, bits: int = 8,
             int4_group_size: int = None) -> 'QATPolicy':
        '''除 embedding/head、路由器、value-residual 门与 HC 参数外，所有线性层都量化。'''
        return cls(
            include=('',),
            exclude=('router', 'embed', 'head', 'lm_head', 'v_res', 'hc_'),
            save_int8_activations=save_int8_activations,
            force_int8=force_int8,
            bits=bits,
            int4_group_size=int4_group_size,
        )

    def should_quantize(self, path: str) -> bool:
        leaf = path.rsplit('.', 1)[-1]
        if leaf in ('gate', 'router'):
            return False
        if any(key in path for key in self.exclude):
            return False
        return any(key in path for key in self.include)


def _make_layer(old: nn.Linear, policy: 'QATPolicy') -> nn.Module:
    '''按 `policy.bits` 选层类型并从 `nn.Linear` 拷贝权重（两条路径的 kwargs 名字不同）。'''
    cls = _LAYER_BY_BITS[policy.bits]
    if cls is Int4Linear:
        return cls.from_linear(
            old,
            save_int4_activations=policy.save_int8_activations,
            force_int4=policy.force_int8,
            group_size=policy.int4_group_size,
        )
    return cls.from_linear(
        old,
        save_int8_activations=policy.save_int8_activations,
        force_int8=policy.force_int8,
    )


def apply_qat_by_name(module: nn.Module, policy: QATPolicy = None) -> int:
    '''
    按 `QATPolicy` 用**完整路径**替换 `nn.Linear`（in-place）。

    与 `apply_qat` 的区别：后者只看叶子名，适合「一把梭」；
    前者看全路径，能表达「FFN 量化、attention 不量化」这种选择性策略。

    替换过程在 `torch.random.fork_rng()` 里进行：量化层的 `__init__` 会初始化权重
    （随后又被 `from_linear` 覆盖），这些多余的随机数消耗会平移全局 RNG，导致
    「同 seed 的 QAT 模型与 baseline 模型后续层权重不同」，使数值对照失去意义。

    Args:
        module: 任意 `nn.Module`。
        policy: 选择策略，默认 `QATPolicy()`（int8、只量化 FFN）。

    Returns:
        int: 被替换的层数。
    '''
    policy = policy if policy is not None else QATPolicy()
    targets = [
        name
        for name, child in module.named_modules()
        if isinstance(child, nn.Linear) and policy.should_quantize(name)
    ]
    with torch.random.fork_rng(devices=[]):
        for name in targets:
            parent_path, _, leaf = name.rpartition('.')
            parent = module.get_submodule(parent_path) if parent_path else module
            setattr(parent, leaf, _make_layer(getattr(parent, leaf), policy))
    return len(targets)


#: 旧名字（int8 时代的 API），行为与 `apply_qat_by_name` 完全一致。
apply_int8_qat_by_name = apply_qat_by_name


def apply_int4_qat_by_name(module: nn.Module, policy: QATPolicy = None) -> int:
    '''
    把 `nn.Linear` 换成 `Int4Linear`（W4A8），选择规则与 `apply_qat_by_name` 相同。

    等价于 `apply_qat_by_name(module, QATPolicy.ffn(bits=4))`，只是默认策略换成
    「只量化 FFN」的 4-bit 版本。
    '''
    policy = policy if policy is not None else QATPolicy.ffn(bits=4)
    if policy.bits != 4:
        policy = QATPolicy(
            include=policy.include,
            exclude=policy.exclude,
            save_int8_activations=policy.save_int8_activations,
            force_int8=policy.force_int8,
            bits=4,
            int4_group_size=policy.int4_group_size,
        )
    return apply_qat_by_name(module, policy)


@torch.no_grad()
def qat_summary(module: nn.Module) -> dict:
    '''
    统计量化覆盖情况（用于日志/自检）。

    Returns:
        dict: `quant_layers`（量化层总数）、`int8_layers`、`int4_layers`、
        `quant_params`（被量化层的 bf16 master 参数量）、`total_params`、
        `ratio`（被量化层参数占比）、`layers`（前 8 个层的路径）。
    '''
    int8_modules = [(n, m) for n, m in module.named_modules() if isinstance(m, Int8Linear)]
    int4_modules = [(n, m) for n, m in module.named_modules() if isinstance(m, Int4Linear)]
    quant_modules = int8_modules + int4_modules
    n_quant = sum(p.numel() for _, m in quant_modules for p in m.parameters())
    n_total = sum(p.numel() for p in module.parameters())
    return {
        'quant_layers': len(quant_modules),
        'int8_layers': len(int8_modules),
        'int4_layers': len(int4_modules),
        'quant_params': int(n_quant),
        # 旧键名（int8 时代），保留以免破坏现有脚本/测试。
        'int8_params': int(n_quant),
        'total_params': int(n_total),
        'ratio': (n_quant / n_total) if n_total else 0.0,
        'layers': [n for n, _ in quant_modules[:8]],
    }


def apply_qat(module: nn.Module, skip_keys=('router',), bits: int = 8) -> int:
    '''
    递归把 `nn.Linear` 换成量化层（in-place），跳过名字里含 `skip_keys` 的层，
    以及名字正好是 `gate` 的层——MoE 的路由器必须留在高精度，否则 top-k 选择
    会被量化噪声打乱。（注意 `gate_up_proj` 这类 FFN 内部投影不算路由器。）

    Args:
        module: 任意 `nn.Module`。
        skip_keys: 命中这些子串的属性名不替换。
        bits: 8 → `Int8Linear`，4 → `Int4Linear`。

    Returns:
        int: 被替换的层数。
    '''
    cls = _LAYER_BY_BITS[bits]
    replaced = 0
    with torch.random.fork_rng(devices=[]):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                if name == 'gate' or any(key in name for key in skip_keys):
                    continue
                setattr(module, name, cls.from_linear(child))
                replaced += 1
            else:
                replaced += apply_qat(child, skip_keys=skip_keys, bits=bits)
    return replaced


#: 旧名字（int8 时代的 API）。
apply_int8_qat = apply_qat
