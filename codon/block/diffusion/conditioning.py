import torch
import torch.nn as nn
from codon.base import BasicModel


class ConditionEmbedder(BasicModel):
    '''
    Global conditioning combiner for DiT: timestep + class + continuous vector.

    The three conditioning sources are orthogonal and each has its own null
    behaviour used by classifier-free guidance (CFG):

    - timestep ``t``: always present (embedded by
      :class:`codon.block.embedding.TimestepMLPEmbedding`).
    - class id ``y``: ``nn.Embedding(num_classes + 1, model_dim)``; index
      ``num_classes`` is a learned null token. During training, samples are
      dropped to the null token with probability ``class_dropout_prob``.
    - global vector ``cond``: ``Linear(global_cond_dim, model_dim)``; during
      training its whole projected contribution is zeroed per sample with
      probability ``cond_dropout_prob`` (null = zero contribution).

    ``drop=True`` forces every source to its null value (used for the
    unconditional branch of CFG).
    '''

    def __init__(
        self,
        model_dim: int,
        num_classes: int = None,
        global_cond_dim: int = None,
        class_dropout_prob: float = 0.0,
        cond_dropout_prob: float = 0.0,
        bias: bool = True,
    ):
        '''
        Args:
            model_dim (int): Dimension of the conditioning vector added to t.
            num_classes (int, optional): Number of classes; None disables class
                conditioning.
            global_cond_dim (int, optional): Input dim of a continuous global
                conditioning vector; None disables it.
            class_dropout_prob (float): Class-conditioning dropout for CFG training.
            cond_dropout_prob (float): Global-vector conditioning dropout.
            bias (bool): Bias of the global projection.
        '''
        super().__init__()
        self.model_dim = model_dim
        self.num_classes = num_classes
        self.global_cond_dim = global_cond_dim
        self.class_dropout_prob = class_dropout_prob
        self.cond_dropout_prob = cond_dropout_prob
        self.class_embedding = (
            nn.Embedding(num_classes + 1, model_dim) if num_classes is not None else None
        )
        self.global_proj = (
            nn.Linear(global_cond_dim, model_dim, bias=bias)
            if global_cond_dim is not None else None
        )

    def forward(
        self,
        t_emb: torch.Tensor,
        y: torch.Tensor = None,
        cond: torch.Tensor = None,
        drop: bool = False,
    ) -> torch.Tensor:
        '''
        Args:
            t_emb (torch.Tensor): ``[B, model_dim]`` timestep embedding.
            y (torch.Tensor, optional): ``[B]`` class ids.
            cond (torch.Tensor, optional): ``[B, global_cond_dim]`` global vector.
            drop (bool): Force all conditioning to the null value.

        Returns:
            torch.Tensor: ``[B, model_dim]`` global conditioning vector.
        '''
        emb = t_emb
        batch = t_emb.size(0)
        device = t_emb.device

        if self.class_embedding is not None:
            null_value = self.num_classes
            if y is None:
                y_ids = torch.full((batch,), null_value, device=device, dtype=torch.long)
            else:
                y_ids = y.to(device=device, dtype=torch.long).reshape(-1)
                if y_ids.numel() == 1 and batch > 1:
                    y_ids = y_ids.expand(batch)
                if y_ids.numel() != batch:
                    raise ValueError(
                        f'y must have {batch} entries (one class id per sample), '
                        f'got {y_ids.numel()}'
                    )
                if drop:
                    y_ids = torch.full_like(y_ids, null_value)
                elif self.training and self.class_dropout_prob > 0:
                    drop_mask = torch.rand(batch, device=device) < self.class_dropout_prob
                    y_ids = torch.where(
                        drop_mask,
                        torch.full_like(y_ids, null_value),
                        y_ids,
                    )
            emb = emb + self.class_embedding(y_ids)
        elif y is not None:
            raise ValueError('y was provided but this model has no class conditioning')

        if self.global_proj is not None:
            if cond is not None and not drop:
                c = torch.as_tensor(cond, device=device).to(dtype=self.global_proj.weight.dtype)
                if c.ndim != 2 or c.size(1) != self.global_cond_dim:
                    raise ValueError(
                        f'cond must be [B, {self.global_cond_dim}], got {tuple(c.shape)}'
                    )
                c = self.global_proj(c)
                if self.training and self.cond_dropout_prob > 0:
                    keep = (
                        torch.rand(batch, device=device) >= self.cond_dropout_prob
                    ).to(dtype=c.dtype).unsqueeze(-1)
                    c = c * keep
                emb = emb + c
        elif cond is not None:
            raise ValueError('cond was provided but this model has no global conditioning')

        return emb
