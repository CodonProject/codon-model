'''
INT8 (W8A8) QAT linear layer.

Forward runs the fused int8 GEMM from `codon.qat.int8`; backward uses STE (straight-through
estimator) computing gradients in bf16 - as in standard QAT, quantisation is treated as identity:

    y = (x_i8 . w_i8) . s_x . s_w            # forward: int8 tensor core
    dx = dy . W,  dw = dy.T . x               # backward: full precision (STE)

Two backward storage strategies:

- `save_int8_activations=False` (default): backward reuses `x` itself, most accurate gradients;
- `save_int8_activations=True`: forward keeps `x_i8` and the per-token scale (1 B/element
  instead of bf16's 2 B) and dequantises on the fly during backward. Saves half of this layer's
  input activations at the cost of one extra dequantisation pass and gradients carrying quantisation noise.

Note (important): **this layer does not reduce parameters** - `weight` stays a bf16 Parameter and
gradients are bf16; that overhead is inherent to QAT. What it saves:

1. forward GEMM bandwidth and FLOPs (measured 2.38x bf16 here at `M=8192, K=768, N=3072`);
2. half of this layer's input activations when `save_int8_activations=True`;
3. at deployment time `weight` can be quantised once into an int8 constant (4x smaller weights),
   with zero dequantisation cost at inference (see `export_int8_weight`).

MoE: when each expert's `fc1`/`fc2` is an `Int8Linear`, the forward automatically becomes
"one small-`M` int8 GEMM per expert"; for small `M` lower `BLOCK_M` (see the defaults in
`codon.qat.int8._triton_launch`).
'''

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.base import BasicModel
from codon.ops.meta import is_meta

from .int8 import (
    _MIN_K_ALIGN as _INT8_K_ALIGN,
    dequantize,
    int8_gemm,
    quantize_per_channel,
    quantize_per_token,
)

__all__ = [
    'Int8Linear',
    'export_int8_weight',
    'fused_gate_up',
    'int8_fast_path_enabled',
    'int8_pair_enabled',
]

# Below this output size the quantisation overhead (per-token activations + per-channel weights) outweighs the GEMM gain.
# Measured N=192 (GQA k/v projections) only 0.78-1.06x, N>=768 (q/o projections, FFN) 1.44-1.76x.
_INT8_MIN_OUT_FEATURES = 256

# Row-count floor for the frozen path: an int8 forward launches at least 3-4 kernels (activation quantisation + GEMM +
# dequantisation epilogue) and each launch costs ~40-50 us on WDDM, so for small M a single bf16
# `F.linear` is in fact faster. Measured (RTX 5070 Laptop, expert gate+up + down, frozen weights):
# int8 is 3-8x slower at M <= 512, 1.33x at M=1024, 2.0x at M=2048, 2.24x at M=4096;
# the crossover is 1024 rows. `force_int8=True` bypasses the floor.
_INT8_FROZEN_MIN_ROWS = 1024


def _qat_cache_disabled() -> bool:
    '''Caches must not be consulted while tracing/compiling (stale Python state).'''
    return (torch.compiler.is_compiling() or torch.jit.is_tracing()
            or torch.onnx.is_in_onnx_export())


def _tensor_sig(t: torch.Tensor):
    '''Identity/version signature used to invalidate weight caches.'''
    return (id(t), t._version, t.device, t.dtype, t.data_ptr())


def _cache_enabled_for(*tensors) -> bool:
    return not _qat_cache_disabled() and not any(is_meta(t) for t in tensors)


def int8_fast_path_enabled(in_features: int, out_features: int) -> bool:
    '''
    Decide whether a linear layer is worth an int8 GEMM (shape only, not batch).

    Measured (RTX 5070 Laptop, bf16 inputs, `M = 1536 / 4096 / 8192`):

    - `N = 768`(q_proj / o_proj):**1.44–1.76×**;
    - `N = 3072` (expert FFN): **1.75-2.38x**;
    - `N = 192` (GQA k/v projection): 0.78-1.06x - per-token activation quantisation costs ~23 us,
      while the bf16 GEMM itself is only 19-85 us: the fixed quantisation cost eats the gain;
    - when `K % 16 != 0` the int8 tensor-core kernel is unavailable and it degrades to
      "dequantise + bf16 matmul" (measured 1.8x slower than plain bf16).
    '''
    return out_features >= _INT8_MIN_OUT_FEATURES and in_features % _INT8_K_ALIGN == 0


class _Int8Matmul(torch.autograd.Function):
    '''int8 forward for `y = x @ W.T` plus STE backward. Bias is added outside (autograd-friendly).'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, save_int8: bool):
        in_features = weight.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        wq, sw = quantize_per_channel(weight)
        out = int8_gemm(xq, wq, sx, sw)
        if save_int8:
            ctx.save_for_backward(xq, sx, wq, sw)
        else:
            ctx.save_for_backward(x2, weight)
        ctx.save_int8 = bool(save_int8)
        return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.save_int8:
            xq, sx, wq, sw = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weight = dequantize(wq, sw, dtype=torch.bfloat16)
        else:
            x2, weight = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_weight = dy.transpose(0, 1) @ x2.to(weight.dtype)
        grad_x = dy @ weight
        return grad_x.reshape(*grad_output.shape[:-1], weight.shape[1]), grad_weight, None


class _Int8MatmulFrozen(torch.autograd.Function):
    '''Inference / frozen path: weights are already int8 constants, so only activations quantise; no weight gradients.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight_i8: torch.Tensor, weight_scale: torch.Tensor):
        in_features = weight_i8.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int8_gemm(xq, weight_i8, sx, weight_scale.reshape(-1, 1))
        ctx.save_for_backward(weight_i8, weight_scale)
        return out.to(x.dtype).reshape(*x.shape[:-1], weight_i8.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_i8, weight_scale = ctx.saved_tensors
        weight = dequantize(weight_i8, weight_scale.reshape(-1, 1), dtype=torch.bfloat16)
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_x = (dy @ weight).reshape(*grad_output.shape[:-1], weight.shape[1])
        return grad_x, None, None


class _Int8MatmulCached(torch.autograd.Function):
    '''Same as `_Int8Matmul`, but takes pre-quantised (per-channel) weights from the layer cache.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, save_int8: bool,
                wq: torch.Tensor, sw: torch.Tensor):
        in_features = weight.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int8_gemm(xq, wq, sx, sw)
        if save_int8:
            ctx.save_for_backward(xq, sx, wq, sw)
        else:
            ctx.save_for_backward(x2, weight)
        ctx.save_int8 = bool(save_int8)
        return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.save_int8:
            xq, sx, wq, sw = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weight = dequantize(wq, sw, dtype=torch.bfloat16)
        else:
            x2, weight = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_weight = dy.transpose(0, 1) @ x2.to(weight.dtype)
        grad_x = dy @ weight
        return (grad_x.reshape(*grad_output.shape[:-1], weight.shape[1]),
                grad_weight, None, None, None)


class Int8Linear(BasicModel):
    '''
    W8A8 quantized linear layer with STE backward.

    Args:
        in_features (int): input dimension.
        out_features (int, optional): output dimension, defaults to `in_features`.
        bias (bool, optional): whether to carry a bias (added in bf16, never quantised).
        save_int8_activations (bool, optional): whether backward keeps only the int8 input
            (halves activation memory, slightly distorts gradients). Default False.
        force_int8 (bool, optional): force the int8 GEMM even when the shape is not worthwhile
            (default decided by `int8_fast_path_enabled`; always int8 after `freeze()`).

    Attributes:
        weight (nn.Parameter): `[out_features, in_features]`, the bf16 master weight.
        bias (nn.Parameter, optional): `[out_features]`.
        last_scale_stats (dict): quantisation-scale stats of the most recent forward (debugging).
    '''

    def __init__(
        self,
        in_features: int,
        out_features: int = None,
        bias: bool = True,
        save_int8_activations: bool = False,
        force_int8: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features if out_features is not None else in_features
        self.save_int8_activations = save_int8_activations
        self.force_int8 = bool(force_int8)
        self.weight = nn.Parameter(torch.empty(self.out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter('bias', None)
        self.last_scale_stats = {}
        self._frozen = False
        self._wq_cache = None
        self._fused_cache = None
        self.register_buffer('weight_i8', None, persistent=False)
        self.register_buffer('weight_scale', None, persistent=False)
        self.reset_parameters()

    def _get_quantized_weight(self):
        '''Per-channel quantised weight, reused while the master weight is unchanged.'''
        if not _cache_enabled_for(self.weight):
            return quantize_per_channel(self.weight)
        key = (_tensor_sig(self.weight),)
        cache = self._wq_cache
        if cache is not None and cache[0] == key:
            return cache[1], cache[2]
        # Quantised weights are pure forward constants: never keep the autograd
        # graph of the quantisation attached, or a cached tensor would pin an old
        # graph and break the next backward pass. Gradients flow through the
        # `weight` input of the custom Function instead.
        with torch.no_grad():
            wq, sw = quantize_per_channel(self.weight)
        self._wq_cache = (key, wq, sw)
        return wq, sw

    def reset_parameters(self):
        '''Same initialisation as `nn.Linear`.'''
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._frozen:
            rows = hidden_states.numel() // self.in_features
            if not self.force_int8 and rows < _INT8_FROZEN_MIN_ROWS:
                # Small M (decode / short prefill): int8's 3-4 launches cost more than a single bf16
                # `F.linear` (measured 3-8x slower at M <= 512), so use the master weight.
                out = F.linear(hidden_states, self.weight.detach(), None)
            else:
                # Deployment path: weights are already int8 constants, so only the int8 GEMM applies.
                out = _Int8MatmulFrozen.apply(hidden_states, self.weight_i8, self.weight_scale)
        elif self.force_int8 or int8_fast_path_enabled(self.in_features, self.out_features):
            wq, sw = self._get_quantized_weight()
            out = _Int8MatmulCached.apply(hidden_states, self.weight,
                                          self.save_int8_activations, wq, sw)
        else:
            # Shape not worthwhile (or K unaligned): compute straight from the bf16 master weight, see `int8_fast_path_enabled`.
            out = F.linear(hidden_states, self.weight, None)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def freeze(self):
        '''Quantise the bf16 weight into int8 constants and cache them; later forwards skip weight quantisation.

        Typical usage: call `freeze()` after QAT training, then run inference / evaluation.
        `weight` is kept after freezing: for row counts below `_INT8_FROZEN_MIN_ROWS` (decode / short
        prefill) it is used for a bf16 `F.linear`, avoiding int8's several launches;
        otherwise only the int8 constants are read.
        '''
        q, s = quantize_per_channel(self.weight.detach())
        self.weight_i8 = q
        self.weight_scale = s
        self._frozen = True
        self._wq_cache = None
        self._fused_cache = None
        return self

    @torch.no_grad()
    def unfreeze(self):
        '''Back to QAT (quantising from the bf16 master weight every step).'''
        self.weight_i8 = None
        self.weight_scale = None
        self._frozen = False
        self._wq_cache = None
        self._fused_cache = None
        return self

    @classmethod
    def from_linear(cls, linear: nn.Linear, save_int8_activations: bool = False,
                    force_int8: bool = False):
        '''Copy weights from an existing `nn.Linear` so output matches before/after replacement (up to quantisation noise).

        Random initialisation during construction runs inside `torch.random.fork_rng()` and **consumes no global RNG**:
        otherwise "same-seed QAT vs baseline" models would differ in later layers, making numeric comparisons meaningless.
        '''
        with torch.random.fork_rng(devices=[]):
            layer = cls(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                save_int8_activations=save_int8_activations,
                force_int8=force_int8,
            )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)
        layer = layer.to(device=linear.weight.device, dtype=linear.weight.dtype)
        return layer

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, out_features={self.out_features}, '
            f'bias={self.bias is not None}, save_int8_activations={self.save_int8_activations}'
        )


def export_int8_weight(layer: Int8Linear):
    '''
    Compress the bf16 master weight into int8 constants for inference.

    Returns:
        (weight_i8, weight_scale, bias): `weight_i8` is int8 `[out, in]`,
        `weight_scale` is `[out, 1]` (float32), `bias` is returned unchanged (may be None).
    '''
    wq, sw = quantize_per_channel(layer.weight.detach())
    bias = layer.bias.detach() if layer.bias is not None else None
    return wq, sw, bias


class _Int8MatmulPair(torch.autograd.Function):
    '''
    int8 forward for `[gate; up] = x @ cat([Wg, Wu]).T` plus STE backward.

    Compared with two `_Int8Matmul` calls: activations quantise once, one GEMM is launched, and the doubled N
    (`hidden -> 2*hidden`) suits the tensor core better - the key fusion point for the MoE expert gated-MLP
    (`MoE._expert_forward` feeds the same input to both the gate/up projections).
    '''

    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_weight: torch.Tensor, up_weight: torch.Tensor,
                save_int8: bool):
        in_features = gate_weight.shape[1]
        n_gate = gate_weight.shape[0]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        wq_g, sw_g = quantize_per_channel(gate_weight)
        wq_u, sw_u = quantize_per_channel(up_weight)
        wq = torch.cat([wq_g, wq_u], dim=0)                    # [2N, K] int8
        sw = torch.cat([sw_g, sw_u], dim=0).reshape(-1, 1)     # [2N, 1]
        out = int8_gemm(xq, wq, sx, sw)
        if save_int8:
            ctx.save_for_backward(xq, sx, wq, sw)
        else:
            ctx.save_for_backward(x2, gate_weight, up_weight)
        ctx.save_int8 = bool(save_int8)
        ctx.n_gate = int(n_gate)
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        if ctx.save_int8:
            xq, sx, wq, sw = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weights = dequantize(wq, sw, dtype=torch.bfloat16)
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
                grad_gate_weight, grad_up_weight, None)


class _Int8MatmulPairFrozen(torch.autograd.Function):
    '''Frozen variant: weights are already int8 constants, so only activations quantise; gradients go to the input only.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight_i8: torch.Tensor, weight_scale: torch.Tensor,
                n_gate: int):
        in_features = weight_i8.shape[1]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int8_gemm(xq, weight_i8, sx, weight_scale.reshape(-1, 1))
        ctx.save_for_backward(weight_i8, weight_scale)
        ctx.n_gate = int(n_gate)
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        weight_i8, weight_scale = ctx.saved_tensors
        weight = dequantize(weight_i8, weight_scale.reshape(-1, 1), dtype=torch.bfloat16)
        n_gate = ctx.n_gate
        dtype = weight.dtype
        dg = grad_gate.reshape(-1, grad_gate.shape[-1]).to(dtype)
        du = grad_up.reshape(-1, grad_up.shape[-1]).to(dtype)
        grad_x = dg @ weight[:n_gate] + du @ weight[n_gate:]
        return grad_x.reshape(*grad_gate.shape[:-1], weight.shape[1]), None, None, None


class _Int8MatmulPairCached(torch.autograd.Function):
    '''Pair GEMM variant with pre-quantised concatenated weights from the fused cache.'''

    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_weight: torch.Tensor, up_weight: torch.Tensor,
                save_int8: bool, wq: torch.Tensor, sw: torch.Tensor):
        in_features = gate_weight.shape[1]
        n_gate = gate_weight.shape[0]
        x2 = x.reshape(-1, in_features)
        xq, sx = quantize_per_token(x2)
        out = int8_gemm(xq, wq, sx, sw)
        if save_int8:
            ctx.save_for_backward(xq, sx, wq, sw)
        else:
            ctx.save_for_backward(x2, gate_weight, up_weight)
        ctx.save_int8 = bool(save_int8)
        ctx.n_gate = int(n_gate)
        gate, up = out.to(x.dtype).reshape(*x.shape[:-1], 2 * n_gate).chunk(2, dim=-1)
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate: torch.Tensor, grad_up: torch.Tensor):
        if ctx.save_int8:
            xq, sx, wq, sw = ctx.saved_tensors
            x2 = dequantize(xq, sx, dtype=torch.bfloat16)
            weights = dequantize(wq, sw, dtype=torch.bfloat16)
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
                grad_gate_weight, grad_up_weight, None, None, None)


def int8_pair_enabled(gate_proj: 'Int8Linear', up_proj: 'Int8Linear',
                      rows: int = None) -> bool:
    '''
    Whether both projections should use the int8 fast path (frozen: row floor; otherwise the shape heuristic).

    Args:
        rows: number of activation rows (`x.numel() // x.shape[-1]`); frozen layers fall back to bf16
            below `_INT8_FROZEN_MIN_ROWS` (launch cost dominates).
    '''
    def _ok(layer: 'Int8Linear') -> bool:
        if layer.force_int8:
            return True
        if layer._frozen:
            return rows is None or rows >= _INT8_FROZEN_MIN_ROWS
        return int8_fast_path_enabled(layer.in_features, layer.out_features)
    return _ok(gate_proj) and _ok(up_proj)


def fused_gate_up(gate_proj: 'Int8Linear', up_proj: 'Int8Linear', x: torch.Tensor):
    '''
    One int8 GEMM computing both gated-MLP projections (gate / up) including bias.

    When both projections are frozen and the row count is small (see `_INT8_FROZEN_MIN_ROWS`) it falls back to a
    bf16 concatenated GEMM - same semantics, just no int8 kernel.

    Args:
        gate_proj, up_proj: same-shaped `Int8Linear` (`in_features` must match).
        x: [..., in_features].

    Returns:
        (gate, up), both shaped `[..., out_features]`.
    '''
    rows = x.numel() // x.shape[-1]
    cache_enabled = _cache_enabled_for(x, gate_proj.weight, up_proj.weight)
    cache = getattr(gate_proj, '_fused_cache', None) if cache_enabled else None
    if (gate_proj._frozen and up_proj._frozen
            and not (gate_proj.force_int8 or up_proj.force_int8)
            and rows < _INT8_FROZEN_MIN_ROWS):
        key = (('bf16', id(up_proj), _tensor_sig(gate_proj.weight),
                _tensor_sig(up_proj.weight)) if cache_enabled else None)
        if cache is not None and cache[0] == key:
            weight = cache[1]
        else:
            weight = torch.cat([gate_proj.weight.detach(), up_proj.weight.detach()], dim=0)
            if cache_enabled:
                gate_proj._fused_cache = (key, weight)
        gate, up = F.linear(x, weight).chunk(2, dim=-1)
        if gate_proj.bias is not None:
            gate = gate + gate_proj.bias.to(gate.dtype)
        if up_proj.bias is not None:
            up = up + up_proj.bias.to(up.dtype)
        return gate, up
    if gate_proj._frozen and up_proj._frozen:
        cache_enabled = cache_enabled and _cache_enabled_for(
            gate_proj.weight_i8, up_proj.weight_i8,
            gate_proj.weight_scale, up_proj.weight_scale)
        cache = getattr(gate_proj, '_fused_cache', None) if cache_enabled else None
        key = (('frozen_i8', id(up_proj), _tensor_sig(gate_proj.weight_i8),
                _tensor_sig(gate_proj.weight_scale), _tensor_sig(up_proj.weight_i8),
                _tensor_sig(up_proj.weight_scale)) if cache_enabled else None)
        if cache is not None and cache[0] == key:
            weight_i8, weight_scale = cache[1], cache[2]
        else:
            weight_i8 = torch.cat([gate_proj.weight_i8, up_proj.weight_i8], dim=0)
            weight_scale = torch.cat([gate_proj.weight_scale, up_proj.weight_scale], dim=0)
            if cache_enabled:
                gate_proj._fused_cache = (key, weight_i8, weight_scale)
        gate, up = _Int8MatmulPairFrozen.apply(x, weight_i8, weight_scale,
                                              gate_proj.out_features)
    else:
        key = (('train_i8', id(up_proj), _tensor_sig(gate_proj.weight),
                _tensor_sig(up_proj.weight),
                bool(gate_proj.save_int8_activations or up_proj.save_int8_activations))
               if cache_enabled else None)
        if cache is not None and cache[0] == key:
            wq, sw = cache[1], cache[2]
        else:
            wq_g, sw_g = gate_proj._get_quantized_weight()
            wq_u, sw_u = up_proj._get_quantized_weight()
            wq = torch.cat([wq_g, wq_u], dim=0)
            sw = torch.cat([sw_g, sw_u], dim=0).reshape(-1, 1)
            if cache_enabled:
                gate_proj._fused_cache = (key, wq, sw)
        gate, up = _Int8MatmulPairCached.apply(
            x, gate_proj.weight, up_proj.weight,
            gate_proj.save_int8_activations or up_proj.save_int8_activations,
            wq, sw,
        )
    if gate_proj.bias is not None:
        gate = gate + gate_proj.bias.to(gate.dtype)
    if up_proj.bias is not None:
        up = up + up_proj.bias.to(up.dtype)
    return gate, up
