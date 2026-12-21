'''
Linear layer with INT4 weights + INT8 activations (W4A8), plus the STE autograd Function used by QAT.

Usage mirrors `codon.qat.Int8Linear`:

```python
from codon.qat import Int4Linear, apply_int4_qat_by_name

layer = Int4Linear.from_linear(nn.Linear(768, 3072))          # per-channel
layer = Int4Linear.from_linear(nn.Linear(768, 3072), group_size=64)   # group-wise
...
layer.freeze()      # after QAT, compress weights into int4 constants, skipping the per-step packing
```

Each training step quantises and packs int4 from the bf16 master weight (packing is pure elementwise,
`~20 us at `K=768`); backward uses STE (quantisation is treated as identity). After inference/freeze the
weight constant is `uint8 [N, K//2]`, a quarter of bf16's memory.

`group_size` only affects weight scale granularity: `None` is per-channel (one scale per row);
`G` means one scale per G K elements (smaller error, float32 accumulation per K block in the GEMM).
'''

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.base import BasicModel
from codon.ops.meta import is_meta

from .int4 import (
    _apply_int4_scale,
    int4_gemm,
    quantize_weight_int4,
    unpack_int4,
)
from .int8 import quantize_per_token, dequantize

__all__ = [
    'Int4Linear',
    'int4_fast_path_enabled',
    'int4_pair_enabled',
    'export_int4_weight',
    'fused_gate_up_int4',
]

# Same empirical floor as int8: when the output size is too small, int4's "quantise + pack + unpack + GEMM"
# several launches lose to a single bf16 `F.linear` (measured worst for the N=192 k/v projections).
_INT4_MIN_OUT_FEATURES = 256

# Frozen small-M floor: the int4 path has 2-3 launches (unpack + GEMM + dequantisation),
# and for small M it costs more than a single bf16 GEMM (measured crossover near 1024 rows).
_INT4_FROZEN_MIN_ROWS = 1024


def _qat_cache_disabled() -> bool:
    '''Caches must not be consulted while tracing/compiling (stale Python state).'''
    return (torch.compiler.is_compiling() or torch.jit.is_tracing()
            or torch.onnx.is_in_onnx_export())


def _tensor_sig(t: torch.Tensor):
    '''Identity/version signature used to invalidate weight caches.'''
    return (id(t), t._version, t.device, t.dtype, t.data_ptr())


def _cache_enabled_for(*tensors) -> bool:
    return not _qat_cache_disabled() and not any(is_meta(t) for t in tensors)


def int4_fast_path_enabled(in_features: int, out_features: int) -> bool:
    '''
    Whether the shape suits a W4A8 GEMM.

    Conditions: `out_features >= 256` (otherwise the bias/activation quantisation launches dominate),
    `in_features % 16 == 0` (int8 tensor-core K alignment).
    '''
    return (
        out_features >= _INT4_MIN_OUT_FEATURES
        and in_features % 16 == 0
        and in_features % 2 == 0
    )


def _check_group_size(group_size, in_features: int) -> None:
    '''Validate `group_size` against the input dim (raise rather than silently degrade).'''
    if group_size is None:
        return
    group_size = int(group_size)
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f'Int4Linear.group_size must be a positive even number, got {group_size}')
    if in_features % group_size != 0:
        raise ValueError(f'Int4Linear.group_size must divide in_features, '
                         f'got group_size={group_size}, in_features={in_features}')


def _dequant_weight(weight_u4: torch.Tensor, weight_scale: torch.Tensor,
                    dtype: torch.dtype, group_size=None) -> torch.Tensor:
    '''Restore the packed weight to bf16 before the STE backward (per-channel / group-wise both supported).'''
    w = unpack_int4(weight_u4, dtype=torch.float32)
    return _apply_int4_scale(w, weight_scale, dtype, group_size)


class _Int4Matmul(torch.autograd.Function):
    '''W4A8 forward for `y = x @ W.T` plus STE backward. Bias is added outside (autograd-friendly).'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, save_int4: bool,
                group_size: int = None):
        in_features = weight.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        w4, sw = quantize_weight_int4(weight, group_size=group_size)
        out = int4_gemm(xq, w4, sx, sw, group_size=group_size)
        if save_int4:
            ctx.save_for_backward(xq, sx, w4, sw)
        else:
            ctx.save_for_backward(x2, w4, sw)
        ctx.save_int4 = bool(save_int4)
        ctx.group_size = group_size
        return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w4, sw = ctx.saved_tensors[-2], ctx.saved_tensors[-1]
        if ctx.save_int4:
            xq, sx, _, _ = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
        else:
            x2 = ctx.saved_tensors[0]
        # STE: treat "quantise + pack + unpack" as identity and use the dequantised weight for gradients.
        weight = _dequant_weight(w4, sw, x2.dtype, ctx.group_size)
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_weight = dy.transpose(0, 1) @ x2.to(weight.dtype)
        grad_x = dy @ weight
        return (grad_x.reshape(*grad_output.shape[:-1], weight.shape[1]),
                grad_weight, None, None)


class _Int4MatmulFrozen(torch.autograd.Function):
    '''Inference / frozen path: weights are packed int4 constants, only activations quantise, no weight gradients.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight_u4: torch.Tensor,
                weight_scale: torch.Tensor, group_size: int = None):
        in_features = 2 * weight_u4.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int4_gemm(xq, weight_u4, sx, weight_scale, group_size=group_size)
        ctx.save_for_backward(weight_u4, weight_scale)
        ctx.group_size = group_size
        return out.to(x.dtype).reshape(*x.shape[:-1], weight_u4.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_u4, weight_scale = ctx.saved_tensors
        weight = _dequant_weight(weight_u4, weight_scale, torch.bfloat16,
                                 ctx.group_size)
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_x = (dy @ weight).reshape(*grad_output.shape[:-1], weight.shape[1])
        return grad_x, None, None, None


class _Int4MatmulCached(torch.autograd.Function):
    '''Same as `_Int4Matmul`, but takes pre-quantised packed weights from the layer cache.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, save_int4: bool,
                group_size: int, w4: torch.Tensor, sw: torch.Tensor):
        in_features = weight.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int4_gemm(xq, w4, sx, sw, group_size=group_size)
        if save_int4:
            ctx.save_for_backward(xq, sx, w4, sw)
        else:
            ctx.save_for_backward(x2, weight)
        ctx.save_int4 = bool(save_int4)
        ctx.group_size = group_size
        return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.save_int4:
            xq, sx, w4, sw = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weight = _dequant_weight(w4, sw, x2.dtype, ctx.group_size)
        else:
            x2, weight = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_weight = dy.transpose(0, 1) @ x2.to(weight.dtype)
        grad_x = dy @ weight
        return (grad_x.reshape(*grad_output.shape[:-1], weight.shape[1]),
                grad_weight, None, None, None, None)


class _Int4MatmulPair(torch.autograd.Function):
    '''
    W4A8 forward for `[gate; up] = x @ cat([Wg, Wu]).T` plus STE backward.

    Compared with two `_Int4Matmul` calls: activations quantise once, one int4 GEMM is launched (N doubled),
    and weights are packed once (`cat` into `[2H, K//2]`). This is the fusion point for the MoE expert gated-MLP:
    `MoE._expert_forward` feeds the same input to both the gate/up projections.
    '''

    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_weight: torch.Tensor, up_weight: torch.Tensor,
                save_int4: bool, group_size: int = None):
        in_features = gate_weight.shape[1]
        n_gate = gate_weight.shape[0]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        pg, sg = quantize_weight_int4(gate_weight, group_size=group_size)
        pu, su = quantize_weight_int4(up_weight, group_size=group_size)
        packed = torch.cat([pg, pu], dim=0)                    # [2N, K//2]
        scale = torch.cat([sg, su], dim=0)                     # [2N, 1] / [2N, K//G]
        out = int4_gemm(xq, packed, sx, scale, group_size=group_size)
        if save_int4:
            ctx.save_for_backward(xq, sx, packed, scale)
        else:
            ctx.save_for_backward(x2, gate_weight, up_weight)
        ctx.save_int4 = bool(save_int4)
        ctx.n_gate = int(n_gate)
        ctx.group_size = group_size
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        if ctx.save_int4:
            xq, sx, packed, scale = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weights = _dequant_weight(packed, scale, torch.bfloat16, ctx.group_size)
            n_gate = ctx.n_gate
            gate_weight, up_weight = weights[:n_gate], weights[n_gate:]
        else:
            x2, gate_weight, up_weight = ctx.saved_tensors
        dtype = gate_weight.dtype
        x_t = x2.to(dtype)
        dg = grad_gate.reshape(-1, grad_gate.shape[-1]).to(dtype)
        du = grad_up.reshape(-1, grad_up.shape[-1]).to(dtype)
        grad_x = dg @ gate_weight + du @ up_weight
        grad_gate_weight = dg.transpose(0, 1) @ x_t
        grad_up_weight = du.transpose(0, 1) @ x_t
        return (grad_x.reshape(*grad_gate.shape[:-1], x2.shape[1]),
                grad_gate_weight, grad_up_weight, None, None)


class _Int4MatmulPairFrozen(torch.autograd.Function):
    '''Frozen variant: weights are already int4 constants, so only activations quantise; gradients go to the input only.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor,
                n_gate: int, group_size: int = None):
        in_features = 2 * packed.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int4_gemm(xq, packed, sx, scale, group_size=group_size)
        ctx.save_for_backward(packed, scale)
        ctx.n_gate = int(n_gate)
        ctx.group_size = group_size
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        packed, scale = ctx.saved_tensors
        weight = _dequant_weight(packed, scale, torch.bfloat16, ctx.group_size)
        n_gate = ctx.n_gate
        dtype = weight.dtype
        dg = grad_gate.reshape(-1, grad_gate.shape[-1]).to(dtype)
        du = grad_up.reshape(-1, grad_up.shape[-1]).to(dtype)
        grad_x = dg @ weight[:n_gate] + du @ weight[n_gate:]
        return grad_x.reshape(*grad_gate.shape[:-1], weight.shape[1]), None, None, None, None


class _Int4MatmulPairCached(torch.autograd.Function):
    '''Pair GEMM variant with pre-quantised packed weights from the fused cache.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_weight: torch.Tensor, up_weight: torch.Tensor,
                save_int4: bool, group_size: int, packed: torch.Tensor, scale: torch.Tensor):
        in_features = gate_weight.shape[1]
        n_gate = gate_weight.shape[0]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int4_gemm(xq, packed, sx, scale, group_size=group_size)
        if save_int4:
            ctx.save_for_backward(xq, sx, packed, scale)
        else:
            ctx.save_for_backward(x2, gate_weight, up_weight)
        ctx.save_int4 = bool(save_int4)
        ctx.n_gate = int(n_gate)
        ctx.group_size = group_size
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        if ctx.save_int4:
            xq, sx, packed, scale = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weights = _dequant_weight(packed, scale, torch.bfloat16, ctx.group_size)
            n_gate = ctx.n_gate
            gate_weight, up_weight = weights[:n_gate], weights[n_gate:]
        else:
            x2, gate_weight, up_weight = ctx.saved_tensors
        dtype = gate_weight.dtype
        x_t = x2.to(dtype)
        dg = grad_gate.reshape(-1, grad_gate.shape[-1]).to(dtype)
        du = grad_up.reshape(-1, grad_up.shape[-1]).to(dtype)
        grad_x = dg @ gate_weight + du @ up_weight
        grad_gate_weight = dg.transpose(0, 1) @ x_t
        grad_up_weight = du.transpose(0, 1) @ x_t
        return (grad_x.reshape(*grad_gate.shape[:-1], x2.shape[1]),
                grad_gate_weight, grad_up_weight, None, None, None, None)


class Int4Linear(BasicModel):
    '''
    W4A8 quantized linear layer with STE backward.

    Args:
        in_features (int): input dimension (must be even; group-wise also needs it divisible by `group_size`).
        out_features (int, optional): output dimension, defaults to `in_features`.
        bias (bool, optional): whether to carry a bias (added in bf16, never quantised).
        save_int4_activations (bool, optional): whether backward keeps only the int8-quantised input
            (saves activation memory, slightly distorts gradients). Default False.
        force_int4 (bool, optional): force the W4A8 GEMM even when the shape is not worthwhile
            (default decided by `int4_fast_path_enabled`; always int4 after `freeze()`).
        group_size (int, optional): weight scale granularity. `None` is per-channel (default);
            `G` means one scale per G K elements (requires `in_features % G == 0` with
            `G` a positive even number), which markedly lowers 4-bit quantisation error.

    Attributes:
        weight (nn.Parameter): `[out_features, in_features]`, the bf16 master weight.
        bias (nn.Parameter, optional): `[out_features]`.
    '''

    def __init__(
        self,
        in_features: int,
        out_features: int = None,
        bias: bool = True,
        save_int4_activations: bool = False,
        force_int4: bool = False,
        group_size: int = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features if out_features is not None else in_features
        self.save_int4_activations = save_int4_activations
        self.force_int4 = bool(force_int4)
        if in_features % 2 != 0:
            raise ValueError(f'Int4Linear requires an even in_features, got {in_features}')
        _check_group_size(group_size, in_features)
        self.group_size = None if group_size is None else int(group_size)
        self.weight = nn.Parameter(torch.empty(self.out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter('bias', None)
        self._frozen = False
        self._wq_cache = None
        self._fused_cache = None
        self.register_buffer('weight_u4', None, persistent=False)
        self.register_buffer('weight_scale', None, persistent=False)
        self.reset_parameters()

    def _get_quantized_weight(self):
        '''Packed int4 weight + scale, reused while the master weight is unchanged.'''
        if not _cache_enabled_for(self.weight):
            return quantize_weight_int4(self.weight, group_size=self.group_size)
        key = (_tensor_sig(self.weight), self.group_size)
        cache = self._wq_cache
        if cache is not None and cache[0] == key:
            return cache[1], cache[2]
        # Keep cached packed weights free of the quantisation autograd graph
        # (gradients flow through the `weight` input of the custom Function).
        with torch.no_grad():
            w4, sw = quantize_weight_int4(self.weight, group_size=self.group_size)
        self._wq_cache = (key, w4, sw)
        return w4, sw

    def reset_parameters(self):
        '''Same initialisation as `nn.Linear`.'''
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._frozen:
            rows = hidden_states.numel() // self.in_features
            if not self.force_int4 and rows < _INT4_FROZEN_MIN_ROWS:
                # Small M (decode / short prefill): unpack + GEMM costs several launches, more than bf16.
                out = F.linear(hidden_states, self.weight.detach(), None)
            else:
                out = _Int4MatmulFrozen.apply(hidden_states, self.weight_u4,
                                              self.weight_scale, self.group_size)
        elif self.force_int4 or int4_fast_path_enabled(self.in_features, self.out_features):
            w4, sw = self._get_quantized_weight()
            out = _Int4MatmulCached.apply(hidden_states, self.weight,
                                          self.save_int4_activations, self.group_size,
                                          w4, sw)
        else:
            out = F.linear(hidden_states, self.weight, None)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def freeze(self):
        '''Quantise the bf16 weight to int4, pack it into constants, and skip quantisation/packing afterwards.

        `weight` is kept after freezing: for row counts below `_INT4_FROZEN_MIN_ROWS` (decode /
        short prefill) it is used for a bf16 `F.linear`; otherwise only `weight_u4` is read.
        '''
        packed, scale = quantize_weight_int4(self.weight.detach(),
                                             group_size=self.group_size)
        self.weight_u4 = packed
        self.weight_scale = scale
        self._frozen = True
        self._wq_cache = None
        self._fused_cache = None
        return self

    @torch.no_grad()
    def unfreeze(self):
        '''Back to QAT (int4 quantisation + packing from the bf16 master weight every step).'''
        self.weight_u4 = None
        self.weight_scale = None
        self._frozen = False
        self._wq_cache = None
        self._fused_cache = None
        return self

    @classmethod
    def from_linear(cls, linear: nn.Linear, save_int4_activations: bool = False,
                    force_int4: bool = False, group_size: int = None):
        '''Copy weights from an existing `nn.Linear`; random init runs inside `fork_rng`, consuming no global RNG.'''
        with torch.random.fork_rng(devices=[]):
            layer = cls(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                save_int4_activations=save_int4_activations,
                force_int4=force_int4,
                group_size=group_size,
            )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer.to(device=linear.weight.device, dtype=linear.weight.dtype)

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, out_features={self.out_features}, '
            f'bias={self.bias is not None}, save_int4_activations={self.save_int4_activations}, '
            f'group_size={self.group_size}'
        )


def int4_pair_enabled(gate_proj: 'Int4Linear', up_proj: 'Int4Linear',
                      rows: int = None) -> bool:
    '''
    Whether both projections should use the fused int4 fast-path GEMM (frozen: row floor; otherwise the shape heuristic).

    Both projections must have the same shape and `group_size` (concatenating scales otherwise makes no sense).

    Args:
        rows: number of activation rows (`x.numel() // x.shape[-1]`); frozen layers fall back to bf16
            below `_INT4_FROZEN_MIN_ROWS`.
    '''
    if not (isinstance(gate_proj, Int4Linear) and isinstance(up_proj, Int4Linear)):
        return False
    if (gate_proj.in_features != up_proj.in_features
            or gate_proj.out_features != up_proj.out_features
            or gate_proj.group_size != up_proj.group_size):
        return False

    def _ok(layer: Int4Linear) -> bool:
        if layer.force_int4:
            return True
        if layer._frozen:
            return rows is None or rows >= _INT4_FROZEN_MIN_ROWS
        return int4_fast_path_enabled(layer.in_features, layer.out_features)

    return _ok(gate_proj) and _ok(up_proj)


def fused_gate_up_int4(gate_proj: 'Int4Linear', up_proj: 'Int4Linear',
                       x: torch.Tensor):
    '''
    One int4 GEMM computing both gated-MLP projections (gate / up) including bias.

    Activations quantise once and weights pack once (concatenated into `[gate; up]`, one W4A8 GEMM).
    When both projections are frozen and the row count is small (see `_INT4_FROZEN_MIN_ROWS`) it falls back to a
    bf16 concatenated GEMM - same semantics, just no int4 kernel.

    Args:
        gate_proj, up_proj: same-shaped `Int4Linear` with the same `group_size`.
        x: [..., in_features].

    Returns:
        (gate, up), both shaped `[..., out_features]`.
    '''
    rows = x.numel() // x.shape[-1]
    cache_enabled = _cache_enabled_for(x, gate_proj.weight, up_proj.weight)
    cache = getattr(gate_proj, '_fused_cache', None) if cache_enabled else None
    grouped_fallback = (gate_proj._frozen and up_proj._frozen
                        and not (gate_proj.force_int4 or up_proj.force_int4)
                        and rows < _INT4_FROZEN_MIN_ROWS)
    if grouped_fallback:
        key = (('bf16', id(up_proj), _tensor_sig(gate_proj.weight),
                _tensor_sig(up_proj.weight)) if cache_enabled else None)
        if cache is not None and cache[0] == key:
            weight = cache[1]
        else:
            weight = torch.cat([gate_proj.weight.detach(), up_proj.weight.detach()], dim=0)
            if cache_enabled:
                gate_proj._fused_cache = (key, weight)
        gate, up = F.linear(x, weight).chunk(2, dim=-1)
    elif gate_proj._frozen and up_proj._frozen:
        cache_enabled = cache_enabled and _cache_enabled_for(
            gate_proj.weight_u4, up_proj.weight_u4,
            gate_proj.weight_scale, up_proj.weight_scale)
        cache = getattr(gate_proj, '_fused_cache', None) if cache_enabled else None
        key = (('frozen_i4', id(up_proj), _tensor_sig(gate_proj.weight_u4),
                _tensor_sig(gate_proj.weight_scale), _tensor_sig(up_proj.weight_u4),
                _tensor_sig(up_proj.weight_scale), gate_proj.group_size)
               if cache_enabled else None)
        if cache is not None and cache[0] == key:
            packed, scale = cache[1], cache[2]
        else:
            packed = torch.cat([gate_proj.weight_u4, up_proj.weight_u4], dim=0)
            scale = torch.cat([gate_proj.weight_scale, up_proj.weight_scale], dim=0)
            if cache_enabled:
                gate_proj._fused_cache = (key, packed, scale)
        gate, up = _Int4MatmulPairFrozen.apply(x, packed, scale,
                                               gate_proj.out_features,
                                               gate_proj.group_size)
    else:
        key = (('train_i4', id(up_proj), _tensor_sig(gate_proj.weight),
                _tensor_sig(up_proj.weight), gate_proj.group_size, up_proj.group_size,
                bool(gate_proj.save_int4_activations or up_proj.save_int4_activations))
               if cache_enabled else None)
        if cache is not None and cache[0] == key:
            packed, scale = cache[1], cache[2]
        else:
            pg, sg = gate_proj._get_quantized_weight()
            pu, su = up_proj._get_quantized_weight()
            packed = torch.cat([pg, pu], dim=0)
            scale = torch.cat([sg, su], dim=0)
            if cache_enabled:
                gate_proj._fused_cache = (key, packed, scale)
        gate, up = _Int4MatmulPairCached.apply(
            x, gate_proj.weight, up_proj.weight,
            gate_proj.save_int4_activations or up_proj.save_int4_activations,
            gate_proj.group_size, packed, scale,
        )
    if gate_proj.bias is not None:
        gate = gate + gate_proj.bias.to(gate.dtype)
    if up_proj.bias is not None:
        up = up + up_proj.bias.to(up.dtype)
    return gate, up


def export_int4_weight(layer: Int4Linear):
    '''
    Compress the bf16 master weight into int4 constants for inference.

    Returns:
        (weight_u4, weight_scale, bias): `weight_u4` is uint8
        `[out, in // 2]`; `weight_scale` is `[out, 1]` (per-channel) or
        `[out, in // group_size]` (group-wise), float32; `bias` unchanged.
    '''
    packed, scale = quantize_weight_int4(layer.weight.detach(),
                                         group_size=layer.group_size)
    bias = layer.bias.detach() if layer.bias is not None else None
    return packed, scale, bias
