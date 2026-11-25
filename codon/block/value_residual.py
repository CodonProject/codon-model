from codon import *
from codon.ops.value_residual import ValueResidualState


class ValueResidualGate(BasicModel):
    '''
    ResFormer（arXiv:2410.17897）的 λ 门：把第 1 层的 value 混进当前层。

        V' = λ1 · V_1 + λ2 · V

    mode 语义：
        'identity'  —— λ1 = λ2 = 0.5，固定（buffer，无梯度）
        'constant'  —— λ1 = λ2 = constant（buffer，无梯度；论文 82M/8 层最优 λ = 2）
        'learnable' —— λ1、λ2 可学，初始化 init（默认 0.5）

    `forward` 只接受 `[B, num_heads, L, head_dim]` 布局（三种 attention 在混合点
    都已 reshape 成这一布局）。族首层（state 里还没登记 V_1）原样返回 value
    —— 等价于该层 λ1 = 0，因此单层 / 每种 value 几何的第一层与「关闭 value
    residual」逐位一致。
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
            value: 当前层 value，`[B, num_heads, L, head_dim]`。
            state: `ValueResidualState`；None 时退化为恒等（不做混合）。

        Returns:
            混合后的 value，形状与 `value` 相同。
        '''
        if state is None:
            return value
        v_first = state.get_or_register(value)
        if v_first is None:
            return value
        dtype = value.dtype
        return self.lambda_first.to(dtype) * v_first + self.lambda_current.to(dtype) * value
