from typing import Optional
import torch
import torch.nn as nn
from codon.base import BasicModel
from codon.block.mlp import MLP
from codon.block.moe import MoEOutput, MoE, ParallelMoE


class DenseFFN(BasicModel):
    def __init__(self, dim: int, hidden_features: int = None, dropout: float = 0.0):
        super().__init__()
        self.mlp = MLP.SwiGLU(
            in_features=dim,
            hidden_features=hidden_features,
            dropout=dropout,
        )
        self.last_aux_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_aux_loss = None
        return self.mlp(x)


class MoEFFN(BasicModel):
    def __init__(
        self,
        dim: int,
        top_k: int = 2,
        num_experts: int = 8,
        num_shared_experts: int = 1,
        use_aux_loss: bool = True,
        use_gate: bool = True,
        hidden_features: Optional[int] = None,
        dropout: float = 0.0,
        parallel_threshold: Optional[int] = 32,
        ep_group=None,
    ):
        super().__init__()
        moe = MoE(
            model_dim=dim,
            top_k=top_k,
            num_experts=num_experts,
            num_shared_experts=num_shared_experts,
            use_aux_loss=use_aux_loss,
            use_gate=use_gate,
            hidden_features=hidden_features,
        )
        if ep_group is not None or (parallel_threshold is not None and num_experts >= parallel_threshold):
            self.moe = ParallelMoE.from_moe(moe, ep_group=ep_group)
        else:
            self.moe = moe
        self.dropout = nn.Dropout(dropout)
        self.last_aux_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: MoEOutput = self.moe(x)
        self.last_aux_loss = output.aux_loss
        return self.dropout(output.output)
