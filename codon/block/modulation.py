from dataclasses import dataclass
import torch
import torch.nn as nn
from codon.base import BasicModel
from codon.block.activation import get_activation


@dataclass
class ModulationOutput:
    scale: torch.Tensor
    shift: torch.Tensor
    output: torch.Tensor


def affine_apply(a, b, x):
    '''Elementwise affine: y = a*x + b.'''
    return a * x + b

class ScaleShiftAffine(BasicModel):
    '''Learnable per-channel affine layer: y = g·x + b, g/b shape (1,1,C).'''
    def __init__(self, channel):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, 1, channel))
        self.b = nn.Parameter(torch.zeros(1, 1, channel))

    def forward(self, x):
        return affine_apply(self.g, self.b, x)


class AffineScan(BasicModel):
    '''Ordered affine maps over a sequence: h_t = a_t·h_{t-1} + b_t.

    a, b are runtime inputs of shape (B, T, ...). Outputs full trajectory.
    '''
    def __init__(self, schedule: str = 'scan'):
        super().__init__()
        if schedule not in ('loop', 'scan'):
            raise ValueError(schedule)
        self.schedule = schedule

    def forward(self, a, b, initial):
        if self.schedule == 'loop':
            out, h = [], initial
            for u, v in zip(a.unbind(1), b.unbind(1)):
                h = affine_apply(u, v, h)
                out.append(h)
            return torch.stack(out, dim=1)

        stride = 1
        while stride < a.size(1):
            b = torch.cat(
                (b[:, :stride], b[:, stride:] + a[:, stride:] * b[:, :-stride]), 1
            )
            a = torch.cat(
                (a[:, :stride], a[:, stride:] * a[:, :-stride]), 1
            )
            stride *= 2
        return b + a * initial[:, None]


class Modulation(BasicModel):
    def __init__(
        self,
        cond_dim,
        out_dim,
        act: str = 'silu'
    ):
        super().__init__()
        self.net = nn.Sequential(
            get_activation(act),
            nn.Linear(cond_dim, out_dim)
        )

    def forward(self, x, condition):
        scale, shift = self.net(condition).chunk(2, dim=-1)
        x = x * scale.unsqueeze(1) + shift.unsqueeze(1)
        return ModulationOutput(
            scale=scale,
            shift=shift,
            output=x
        )

