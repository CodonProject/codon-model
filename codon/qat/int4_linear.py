'''
INT4 权重 + INT8 激活（W4A8）的 Linear 层与 QAT 用的 STE autograd Function。

用法与 `codon.qat.Int8Linear` 对称：

```python
from codon.qat import Int4Linear, apply_int4_qat_by_name

layer = Int4Linear.from_linear(nn.Linear(768, 3072))          # per-channel
layer = Int4Linear.from_linear(nn.Linear(768, 3072), group_size=64)   # group-wise
...
layer.freeze()      # QAT 结束后把权重压成 int4 常量，跳过每步打包
```

训练时每步从 bf16 master 权重现做 int4 量化 + 打包（打包本身是纯 elementwise，
`K=768` 时 ~20 µs），反向走 STE（量化环节视作恒等）。推理/冻结后权重常量是
`uint8 [N, K//2]`，显存只有 bf16 的 1/4。

`group_size` 只影响权重的 scale 粒度：`None` 是 per-channel（一行一个 scale），
给 `G` 则每 G 个 K 元素一个 scale（误差更小，GEMM 时按 K 块 float32 累加）。
'''

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.base import BasicModel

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

# 与 int8 相同的经验门限：输出特征数太小时，int4 的「量化+打包+解包+GEMM」
# 几次 launch 不如一次 bf16 `F.linear`（实测 N=192 的 k/v 投影最差）。
_INT4_MIN_OUT_FEATURES = 256

# 冻结后小 M 的门限：int4 路径有 2–3 次 launch（解包 + GEMM + 反量化），
# M 小的时候比 bf16 单次 GEMM 还贵（实测交叉点在 1024 行附近）。
_INT4_FROZEN_MIN_ROWS = 1024


def int4_fast_path_enabled(in_features: int, out_features: int) -> bool:
    '''
    形状是否适合走 W4A8 GEMM。

    条件：`out_features >= 256`（否则偏置/激活量化的 launch 占比过高）、
    `in_features % 16 == 0`（int8 tensor core 的 K 对齐）。
    '''
    return (
        out_features >= _INT4_MIN_OUT_FEATURES
        and in_features % 16 == 0
        and in_features % 2 == 0
    )


def _check_group_size(group_size, in_features: int) -> None:
    '''校验 `group_size` 与输入维度是否相容（不合法时直接报错，避免静默降级）。'''
    if group_size is None:
        return
    group_size = int(group_size)
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f'Int4Linear.group_size 必须是正偶数，得到 {group_size}')
    if in_features % group_size != 0:
        raise ValueError(f'Int4Linear.group_size 必须整除 in_features，'
                         f'得到 group_size={group_size}, in_features={in_features}')


def _dequant_weight(weight_u4: torch.Tensor, weight_scale: torch.Tensor,
                    dtype: torch.dtype, group_size=None) -> torch.Tensor:
    '''STE 反向前把打包权重还原成 bf16（per-channel / group-wise 都支持）。'''
    w = unpack_int4(weight_u4, dtype=torch.float32)
    return _apply_int4_scale(w, weight_scale, dtype, group_size)


class _Int4Matmul(torch.autograd.Function):
    '''`y = x @ Wᵀ` 的 W4A8 前向 + STE 反向。bias 在外部相加（便于 autograd）。'''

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
        # STE：把「量化 + 打包 + 解包」视作恒等，用反量化后的权重算梯度。
        weight = _dequant_weight(w4, sw, x2.dtype, ctx.group_size)
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(weight.dtype)
        grad_weight = dy.transpose(0, 1) @ x2.to(weight.dtype)
        grad_x = dy @ weight
        return (grad_x.reshape(*grad_output.shape[:-1], weight.shape[1]),
                grad_weight, None, None)


class _Int4MatmulFrozen(torch.autograd.Function):
    '''推理/冻结路径：权重已是打包的 int4 常量，只量化激活，梯度不回传到权重。'''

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


class _Int4MatmulPair(torch.autograd.Function):
    '''
    `[gate; up] = x @ cat([Wg, Wu])ᵀ` 的 W4A8 前向 + STE 反向。

    与两次 `_Int4Matmul` 相比：激活只量化一次、int4 GEMM 只发一次（N 维翻倍）、
    权重也只打包一次（`cat` 到 `[2H, K//2]`）。这是 MoE 专家 gated-MLP 的融合点：
    `MoE._expert_forward` 里同一份输入要喂 gate/up 两个投影。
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
    '''冻结版：权重已是 int4 常量，只量化激活；梯度只回传到输入。'''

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


class Int4Linear(BasicModel):
    '''
    W4A8 quantized linear layer with STE backward.

    Args:
        in_features (int): 输入维度（必须是偶数；group-wise 时还要被 `group_size` 整除）。
        out_features (int, optional): 输出维度，默认等于 `in_features`。
        bias (bool, optional): 是否带 bias（bias 以 bf16 相加，不量化）。
        save_int4_activations (bool, optional): 反向是否只保存 int8 量化后的输入
            （省激活显存，梯度略微失真）。默认 False。
        force_int4 (bool, optional): 即使形状不划算也强制走 W4A8 GEMM
            （默认按 `int4_fast_path_enabled` 自动判断；`freeze()` 后总是走 int4）。
        group_size (int, optional): 权重 scale 粒度。`None` 为 per-channel（默认）；
            给 `G` 时每 G 个 K 元素一个 scale（要求 `in_features % G == 0`，
            `G` 为正偶数），能显著降低 4-bit 量化误差。

    Attributes:
        weight (nn.Parameter): `[out_features, in_features]`，bf16 master 权重。
        bias (nn.Parameter, optional): `[out_features]`。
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
            raise ValueError(f'Int4Linear 要求 in_features 为偶数，得到 {in_features}')
        _check_group_size(group_size, in_features)
        self.group_size = None if group_size is None else int(group_size)
        self.weight = nn.Parameter(torch.empty(self.out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter('bias', None)
        self._frozen = False
        self.register_buffer('weight_u4', None, persistent=False)
        self.register_buffer('weight_scale', None, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        '''与 `nn.Linear` 相同的初始化。'''
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._frozen:
            rows = hidden_states.numel() // self.in_features
            if not self.force_int4 and rows < _INT4_FROZEN_MIN_ROWS:
                # 小 M（decode / 短 prefill）：解包 + GEMM 的多次 launch 比 bf16 贵。
                out = F.linear(hidden_states, self.weight.detach(), None)
            else:
                out = _Int4MatmulFrozen.apply(hidden_states, self.weight_u4,
                                              self.weight_scale, self.group_size)
        elif self.force_int4 or int4_fast_path_enabled(self.in_features, self.out_features):
            out = _Int4Matmul.apply(hidden_states, self.weight,
                                    self.save_int4_activations, self.group_size)
        else:
            out = F.linear(hidden_states, self.weight, None)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def freeze(self):
        '''把 bf16 权重量化成 int4 并打包成常量，之后前向跳过权重量化/打包。

        冻结后 `weight` 仍保留：行数小于 `_INT4_FROZEN_MIN_ROWS`（decode /
        短 prefill）时用它走 bf16 `F.linear`，其余情况只读 `weight_u4`。
        '''
        packed, scale = quantize_weight_int4(self.weight.detach(),
                                             group_size=self.group_size)
        self.weight_u4 = packed
        self.weight_scale = scale
        self._frozen = True
        return self

    @torch.no_grad()
    def unfreeze(self):
        '''回到 QAT（每步从 bf16 master 权重做 int4 量化 + 打包）。'''
        self.weight_u4 = None
        self.weight_scale = None
        self._frozen = False
        return self

    @classmethod
    def from_linear(cls, linear: nn.Linear, save_int4_activations: bool = False,
                    force_int4: bool = False, group_size: int = None):
        '''从已有 `nn.Linear` 拷贝权重构造；随机初始化在 `fork_rng` 里跑，不消耗全局 RNG。'''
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
    两个投影是否都该走 int4 快路径的融合 GEMM（冻结后看行数下限；否则看形状启发式）。

    两个投影必须同形状、同 `group_size`（否则拼 scale 没有意义）。

    Args:
        rows: 激活的行数（`x.numel() // x.shape[-1]`）；冻结层在 `rows` 小于
            `_INT4_FROZEN_MIN_ROWS` 时会退回 bf16。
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
    一次 int4 GEMM 同时算 gated-MLP 的 gate / up 两个投影（含 bias）。

    激活只量化一次、权重只打包一次（拼接成 `[gate; up]` 后一趟 W4A8 GEMM）。
    冻结的两个投影在行数过小（见 `_INT4_FROZEN_MIN_ROWS`）时退回 bf16 的拼接
    GEMM —— 语义相同，只是不走 int4 kernel。

    Args:
        gate_proj, up_proj: 同形状、同 `group_size` 的 `Int4Linear`。
        x: [..., in_features]。

    Returns:
        (gate, up)，形状均为 `[..., out_features]`。
    '''
    rows = x.numel() // x.shape[-1]
    grouped_fallback = (gate_proj._frozen and up_proj._frozen
                        and not (gate_proj.force_int4 or up_proj.force_int4)
                        and rows < _INT4_FROZEN_MIN_ROWS)
    if grouped_fallback:
        weight = torch.cat([gate_proj.weight.detach(), up_proj.weight.detach()], dim=0)
        gate, up = F.linear(x, weight).chunk(2, dim=-1)
    elif gate_proj._frozen and up_proj._frozen:
        packed = torch.cat([gate_proj.weight_u4, up_proj.weight_u4], dim=0)
        scale = torch.cat([gate_proj.weight_scale, up_proj.weight_scale], dim=0)
        gate, up = _Int4MatmulPairFrozen.apply(x, packed, scale,
                                               gate_proj.out_features,
                                               gate_proj.group_size)
    else:
        gate, up = _Int4MatmulPair.apply(
            x, gate_proj.weight, up_proj.weight,
            gate_proj.save_int4_activations or up_proj.save_int4_activations,
            gate_proj.group_size,
        )
    if gate_proj.bias is not None:
        gate = gate + gate_proj.bias.to(gate.dtype)
    if up_proj.bias is not None:
        up = up + up_proj.bias.to(up.dtype)
    return gate, up


def export_int4_weight(layer: Int4Linear):
    '''
    把 bf16 master 权重压成 int4 常量，供推理使用。

    Returns:
        (weight_u4, weight_scale, bias)：`weight_u4` 为 uint8
        `[out, in // 2]`；`weight_scale` 为 `[out, 1]`（per-channel）或
        `[out, in // group_size]`（group-wise），float32；`bias` 原样。
    '''
    packed, scale = quantize_weight_int4(layer.weight.detach(),
                                         group_size=layer.group_size)
    bias = layer.bias.detach() if layer.bias is not None else None
    return packed, scale, bias
