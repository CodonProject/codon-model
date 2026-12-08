'''
QAT (quantisation-aware training) policy: decides which `nn.Linear` layers become `Int8Linear` / `Int4Linear`.

- `QATPolicy`: selects by **full module path** (`include` / `exclude`, routers always skipped),
  `bits` picks the weight width (8 -> W8A8, 4 -> W4A8);
- `apply_qat_by_name(module, policy)`: in-place replacement per policy, consuming no global RNG;
  `apply_int8_qat_by_name` is its legacy alias (equivalent);
- `apply_qat(module, skip_keys, bits)`: old API, leaf name only, skipping layers containing `skip_keys` or `gate`;
- `qat_summary(module)`: reports quantisation coverage (layer count / parameter share / the first few paths).

The `Int8Linear` / `Int4Linear` classes and fast-path heuristics live in `codon.qat.int8_linear` /
`codon.qat.int4_linear`; fused GEMMs live in `codon.qat.int8` / `codon.qat.int4`.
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

#: `bits` -> layer type. Both paths expose symmetric APIs; only width/error differ.
_LAYER_BY_BITS = {8: Int8Linear, 4: Int4Linear}


@dataclass
class QATPolicy:
    '''
    Decide which `nn.Linear` layers to quantise by **module path**.

    Default policy "quantise FFN only, keep everything else bf16":

    - `include=('ffn',)`: only linear layers whose path contains `...ffn...` are quantised (expert FFN / dense FFN);
    - `exclude`: attention projections, embedding/head, norms, value-residual gates and HC mixing params always stay bf16;
    - leaf names `gate` / `router` are always skipped (MoE routers need full precision or quantisation noise scrambles top-k).

    For more aggressive coverage pass `include=('ffn', 'attn')`; for everything use `include=('',)`.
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
    # force the quantised GEMM, ignoring the narrow-layer heuristic (tests / comparisons). Equivalent to `force_int4` at `bits=4`.
    force_int8: bool = False
    #: Weight width: 8 -> `Int8Linear` (W8A8), 4 -> `Int4Linear` (W4A8).
    bits: int = 8
    #: Weight scale granularity at `bits=4`: None = per-channel, G = one scale per G K elements.
    #: ignored at `bits=8` (int8 always uses per-channel).
    int4_group_size: int = None

    def __post_init__(self):
        if self.bits not in _LAYER_BY_BITS:
            raise ValueError(f'QATPolicy.bits supports only 4 or 8, got {self.bits}')

    @classmethod
    def ffn(cls, save_int8_activations: bool = False,
            force_int8: bool = False, bits: int = 8,
            int4_group_size: int = None) -> 'QATPolicy':
        '''Quantise FFN only (expert FFN / dense FFN). The default and usually the best accuracy/cost trade-off.'''
        return cls(save_int8_activations=save_int8_activations, force_int8=force_int8,
                   bits=bits, int4_group_size=int4_group_size)

    @classmethod
    def attention(cls, save_int8_activations: bool = False,
                  force_int8: bool = False, bits: int = 8,
                  int4_group_size: int = None) -> 'QATPolicy':
        '''
        Quantise attention projections only (`q_proj` / `k_proj` / `v_proj` / `o_proj`).

        QK-norm, RoPE, output gates (`g_proj` through sigmoid) and the KV cache stay high precision:
        gates and pre-softmax normalisation are the most sensitive to quantisation noise and gain the least.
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
        '''Quantise FFN + attention projections (KV/QK-norm/gates/embeddings stay high precision).'''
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
        '''Quantise every linear layer except embedding/head, routers, value-residual gates and HC params.'''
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
    '''Pick the layer type from `policy.bits` and copy weights from `nn.Linear` (the two paths use different kwarg names).'''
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
    Replace `nn.Linear` in place using **full paths** per `QATPolicy`.

    Unlike `apply_qat`, which only looks at leaf names (all-or-nothing),
    this one sees full paths and can express selective policies such as "quantise FFN, not attention".

    Replacement runs inside `torch.random.fork_rng()`: quantised layers' `__init__` initialises weights
    (overwritten by `from_linear` afterwards); that extra RNG consumption would shift the global RNG, making
    "same-seed QAT and baseline models differ in later layers" and invalidating numeric comparisons.

    Args:
        module: any `nn.Module`.
        policy: selection policy, defaults to `QATPolicy()` (int8, FFN only).

    Returns:
        int: number of replaced layers.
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


#: Legacy name (int8-era API); identical to `apply_qat_by_name`.
apply_int8_qat_by_name = apply_qat_by_name


def apply_int4_qat_by_name(module: nn.Module, policy: QATPolicy = None) -> int:
    '''
    Replace `nn.Linear` with `Int4Linear` (W4A8); same selection rules as `apply_qat_by_name`.

    Equivalent to `apply_qat_by_name(module, QATPolicy.ffn(bits=4))`, with the default switched to
    the 4-bit "FFN only" policy.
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
    Report quantisation coverage (for logging / self-checks).

    Returns:
        dict: `quant_layers` (total quantised layers), `int8_layers`, `int4_layers`,
        `quant_params` (bf16 master parameter count of quantised layers), `total_params`,
        `ratio` (their parameter share), `layers` (paths of the first 8).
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
        # legacy keys (int8 era) kept so existing scripts/tests do not break.
        'int8_params': int(n_quant),
        'total_params': int(n_total),
        'ratio': (n_quant / n_total) if n_total else 0.0,
        'layers': [n for n, _ in quant_modules[:8]],
    }


def apply_qat(module: nn.Module, skip_keys=('router',), bits: int = 8) -> int:
    '''
    Recursively replace `nn.Linear` with quantised layers in place, skipping layers whose name contains `skip_keys`,
    and layers named exactly `gate` - MoE routers must stay high precision or top-k selection
    is scrambled by quantisation noise. (`gate_up_proj` and similar FFN projections do not count as routers.)

    Args:
        module: any `nn.Module`.
        skip_keys: attribute names containing these substrings are not replaced.
        bits: 8 → `Int8Linear`,4 → `Int4Linear`.

    Returns:
        int: number of replaced layers.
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


#: Legacy name (int8-era API).
apply_int8_qat = apply_qat
