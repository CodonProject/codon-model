'''
From 'Value Residual Learning' / ResFormer [arXiv:2410.17897 cs.CL]

Reuses the first layer's value as a residual connection through every layer; the mixing happens before the value enters attention
(both value paths share the current layer's single attention matrix):

    V_n' = λ_{n,1} · V_1 + λ_{n,2} · (H_{n-1} W_n^V),      V_1 = H_0 W_1^V

The first layer has no V_1 to mix in (it is V_1 itself), so it does not take part. lambda is **two scalars per layer**,
not per channel; Identity uses lambda1 = lambda2 = 0.5, Constant uses lambda1 = lambda2 = lambda (the paper reports an optimum
lambda = 2 for 82M/8 layers), and Learnable makes both learnable.
'''
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch


@dataclass
class ValueResidualState:
    '''Value-residual carrier for a single forward pass.

    Families are split by "value geometry" `(num_heads, head_dim)`: different attention types in the stack have
    different value dimensions (GDN: [B, 8, L, 128], GQA: [B, 2, L, 96]), and values of different shapes cannot be added.
    So the **first layer that appears in each family** registers that step's value as V_1 (equivalent to lambda1 = 0 for that layer),
    and the later layers of the same family consume it.

    The state is created anew on every forward and never persisted across calls: with incremental prefill and token-by-token decode,
    each step's V_1 is computed on the fly by the first layer of the chunk that step belongs to; the mixed value is already written into the recurrent
    state / KV cache, so the cache contract does not change at all.
    '''
    store: Dict[Tuple[int, int], torch.Tensor] = field(default_factory=dict)

    def get_or_register(self, value: torch.Tensor) -> Optional[torch.Tensor]:
        '''Return the registered V_1 of this family; on the family's first call it registers `value` and returns None.'''
        key = (int(value.shape[1]), int(value.shape[-1]))
        v_first = self.store.get(key)
        if v_first is None:
            self.store[key] = value
            return None
        return v_first

    def reset(self):
        '''Clear every family (used when reusing the same state across several sequences).'''
        self.store.clear()

    def __len__(self) -> int:
        '''Number of registered families.'''
        return len(self.store)
