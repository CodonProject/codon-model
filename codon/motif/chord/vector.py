import torch
from codon.base import BasicModel

from codon.block.mlp import MLP

from .config import MotifChordConfig


class MotifChordVectorProjector(BasicModel):
    '''
    Row-wise projection tower from continuous-vector modalities (action / proprioception / touch) to model_dim.

    Difference from the vision / audio towers: there is no frozen encoder here, because the tensor the caller passes is the feature
    itself (`[T, in_features]`, or `[in_features]` for a single step). After the row-wise linear projection it is written to
    the placeholder positions of codon.j2, so **the number of output rows matches the number of input rows one-to-one** -- Session's
    `_expand_vector_blocks` expands `<|action_pad|>` by that same row count.

    Shape convention: `MotifChord._inject_modality` calls `item.unsqueeze(0)` on every input,
    then `squeeze(0)` to get back `[N, model_dim]`, so this tower must return `[1, N, model_dim]`
    (consistent with the vision tower returning `[1, num_patches, dim]`).
    '''

    def __init__(self, config: MotifChordConfig, in_features: int):
        super().__init__()
        self.config = config
        self.in_features = int(in_features)

        self.proj = MLP(
            in_features=self.in_features,
            hidden_features=int(getattr(config, 'vector_hidden_dim', 0) or config.model_dim),
            out_features=config.model_dim,
            bias=False,
            dropout=config.dropout,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = values.float()
        if values.dim() == 1:                      # [D] -> [1, D]
            values = values.unsqueeze(0)
        if values.dim() == 2:                      # [T, D] -> [1, T, D]
            values = values.unsqueeze(0)
        return self.proj(values)
