import torch
import torch.nn as nn
from codon.base import BasicModel
from codon.ops.value_residual import ValueResidualState


class ValueResidualGate(BasicModel):
    '''
    The lambda gate of ResFormer (arXiv:2410.17897): mixes the first layer's value into the current layer.

        V' = λ1 · V_1 + λ2 · V

    mode semantics:
        'identity'  -- lambda1 = lambda2 = 0.5, fixed (buffer, no gradient)
        'constant'  -- lambda1 = lambda2 = constant (buffer, no gradient; the paper's optimum for 82M/8 layers is lambda = 2)
        'learnable' -- lambda1, lambda2 are learnable, initialised to init (0.5 by default)

    `forward` only accepts the `[B, num_heads, L, head_dim]` layout (all three attention types are reshaped
    into it at the mixing point). The first layer of a family (V_1 not yet registered in the state) returns value unchanged
    -- equivalent to lambda1 = 0 for that layer, so a single layer / the first layer of every value geometry is bit-identical to
    "value residual disabled".
    '''
    MODES = ('identity', 'constant', 'learnable')

    def __init__(self, mode: str = 'learnable', init: float = 0.5, constant: float = 2.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f'value_residual mode must be one of {self.MODES}, got {mode!r}')
        self.mode = mode
        if mode == 'learnable':
            self.lambda_first = nn.Parameter(torch.tensor(float(init)))
            self.lambda_current = nn.Parameter(torch.tensor(float(init)))
        elif mode == 'identity':
            self.register_buffer('lambda_first', torch.tensor(0.5))
            self.register_buffer('lambda_current', torch.tensor(0.5))
        else:  # 'constant'
            self.register_buffer('lambda_first', torch.tensor(float(constant)))
            self.register_buffer('lambda_current', torch.tensor(float(constant)))

    def forward(self, value: torch.Tensor, state: ValueResidualState = None) -> torch.Tensor:
        '''
        Args:
            value: the current layer's value, `[B, num_heads, L, head_dim]`.
            state: `ValueResidualState`; None degrades to identity (no mixing).

        Returns:
             the mixed value, same shape as `value`.
        '''
        if state is None:
            return value
        v_first = state.get_or_register(value)
        if v_first is None:
            return value
        dtype = value.dtype
        return self.lambda_first.to(dtype) * v_first + self.lambda_current.to(dtype) * value
