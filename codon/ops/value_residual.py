'''
From 'Value Residual Learning' / ResFormer [arXiv:2410.17897 cs.CL]

把第 1 层的 value 逐层复用成残差连接，混合发生在 value 进入 attention 之前
（两路 value 共享当前层同一个 attention 矩阵）：

    V_n' = λ_{n,1} · V_1 + λ_{n,2} · (H_{n-1} W_n^V),      V_1 = H_0 W_1^V

第 1 层没有 V_1 可混（它本身就是 V_1），故不参与混合。λ 是**每层两个标量**，
不是逐通道；Identity 取 λ1 = λ2 = 0.5，Constant 取 λ1 = λ2 = λ（论文 82M/8 层
最优 λ = 2），Learnable 让两者可学。
'''
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch


@dataclass
class ValueResidualState:
    '''一次 forward 内的 value-residual 载体。

    按「value 几何」`(num_heads, head_dim)` 分族：混合栈里不同类型的 attention
    value 维度不同（GDN: [B, 8, L, 128]，GQA: [B, 2, L, 96]），形状不同就不能互加。
    于是每族**第一个出现的层**把当步的 value 登记为 V_1（等价于该层 λ1 = 0），
    同族后续层消费它。

    state 每次 forward 新建、不跨调用持久化：增量 prefill 与逐 token decode 时，
    每步的 V_1 都由该步所在 chunk 的第一层现算；混合后的 value 已经写进递归
    状态 / KV cache，所以 cache 契约完全不用改。
    '''
    store: Dict[Tuple[int, int], torch.Tensor] = field(default_factory=dict)

    def get_or_register(self, value: torch.Tensor) -> Optional[torch.Tensor]:
        '''返回本族已登记的 V_1；该族首次调用时登记 `value` 并返回 None。'''
        key = (int(value.shape[1]), int(value.shape[-1]))
        v_first = self.store.get(key)
        if v_first is None:
            self.store[key] = value
            return None
        return v_first

    def reset(self):
        '''清空所有族（复用同一个 state 跑多段序列时用）。'''
        self.store.clear()

    def __len__(self) -> int:
        '''已登记的族数。'''
        return len(self.store)
