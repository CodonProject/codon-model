'''
Representation Alignment (REPA) loss for diffusion transformers.

Reference: "Representation Alignment for Generation: Training Diffusion
Transformers Is Easier Than You Think" (arXiv:2410.06940).

The module contains:
- ``REPAProjector``: trainable 3-layer MLP projecting DiT hidden tokens into
  the feature space of a frozen pretrained encoder.
- ``repa_loss``: functional negative mean cosine similarity between the
  projected hidden features and (stop-gradient) teacher features.
- ``REPALoss``: ``BasicLoss`` wrapper registering the projector and the loss,
  usable through ``build_loss('repa', ...)``.
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.loss.base import BasicLoss, LossOutput, register_loss


class REPAProjector(nn.Module):
    '''
    Trainable MLP projector for REPA.

    Maps DiT hidden states ``[..., hidden_size]`` to teacher feature dimension
    ``z_dim`` following the official REPA implementation:
    ``Linear(hidden_size, projector_dim) -> SiLU -> Linear(projector_dim,
    projector_dim) -> SiLU -> Linear(projector_dim, z_dim)``.

    Args:
        hidden_size (int): DiT hidden dimension.
        z_dim (int): Encoder feature dimension.
        projector_dim (int): Width of the projector MLP, default 2048.
    '''

    def __init__(self, hidden_size: int, z_dim: int, projector_dim: int = 2048) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.z_dim = z_dim
        self.projector_dim = projector_dim
        self.net = nn.Sequential(
            nn.Linear(hidden_size, projector_dim),
            nn.SiLU(),
            nn.Linear(projector_dim, projector_dim),
            nn.SiLU(),
            nn.Linear(projector_dim, z_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def repa_loss(h_proj: torch.Tensor, z_tilde: torch.Tensor) -> torch.Tensor:
    '''
    Compute the REPA alignment loss: negative mean cosine similarity.

    Both inputs must have the same shape ``[..., D]`` (for example
    ``[B, N, D]`` patch tokens or ``[B, T, D]`` audio tokens). The loss is
    averaged over all token positions and batch entries. Computations are
    promoted to at least float32 for numerical stability and the target
    ``z_tilde`` is detached (stop-gradient).

    Args:
        h_proj (torch.Tensor): Projected DiT hidden features, shape ``[..., D]``.
        z_tilde (torch.Tensor): Frozen-encoder features, same shape as
            ``h_proj``. Gradients are not propagated into this tensor.

    Returns:
        torch.Tensor: Scalar loss ``-mean(cos(h_proj, z_tilde))`` in ``[-1, 1]``.
    '''
    if not isinstance(h_proj, torch.Tensor) or not isinstance(z_tilde, torch.Tensor):
        raise TypeError(
            f'repa_loss expects torch.Tensor inputs, got {type(h_proj).__name__} '
            f'and {type(z_tilde).__name__}'
        )
    if h_proj.ndim < 1 or z_tilde.ndim < 1:
        raise ValueError(
            f'repa_loss expects tensors with at least 1 dimension, got shapes '
            f'{tuple(h_proj.shape)} and {tuple(z_tilde.shape)}'
        )
    if h_proj.shape != z_tilde.shape:
        raise ValueError(
            f'repa_loss expects hidden and target features with the same shape, '
            f'got {tuple(h_proj.shape)} and {tuple(z_tilde.shape)}. Reshape or '
            'interpolate the encoder features to match the DiT token grid.'
        )
    if not h_proj.is_floating_point() or not z_tilde.is_floating_point():
        raise TypeError(
            'repa_loss expects floating-point tensors, got '
            f'{h_proj.dtype} and {z_tilde.dtype}'
        )

    dtype = torch.promote_types(h_proj.dtype, z_tilde.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    h_proj = F.normalize(h_proj.to(dtype), dim=-1)
    z_tilde = F.normalize(z_tilde.detach().to(dtype), dim=-1)
    return -(h_proj * z_tilde).sum(dim=-1).mean()


@register_loss('repa')
class REPALoss(BasicLoss):
    '''
    REPA alignment loss module.

    Owns a trainable :class:`REPAProjector` and aligns projected DiT hidden
    states (for example the token features returned by
    ``DiT.forward(..., hidden_layer_indices=k)``) with features from a frozen
    encoder:

    ``loss = -mean(cos(projector(hidden_states), target_features))``

    The target features are detached inside the loss. Typical training uses
    this loss with weight 0.5 added to the diffusion loss:
    ``total = diff_loss + 0.5 * repa_out.loss``. The projector parameters must
    be optimized together with the denoiser; encoder features should be
    computed on clean inputs under ``torch.no_grad()``.

    Args:
        hidden_size (int): DiT hidden dimension.
        z_dim (int): Encoder feature dimension.
        projector_dim (int): Width of the projector MLP, default 2048.
    '''

    def __init__(self, hidden_size: int, z_dim: int, projector_dim: int = 2048) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.z_dim = z_dim
        self.projector_dim = projector_dim
        self.projector = REPAProjector(hidden_size, z_dim, projector_dim)

    def forward(self, hidden_states: torch.Tensor, target_features: torch.Tensor) -> LossOutput:
        if not isinstance(hidden_states, torch.Tensor) or not isinstance(target_features, torch.Tensor):
            raise TypeError('REPALoss expects torch.Tensor hidden_states and target_features')
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f'hidden_states must have shape [..., {self.hidden_size}], '
                f'got {tuple(hidden_states.shape)}'
            )
        if target_features.shape[:-1] != hidden_states.shape[:-1]:
            raise ValueError(
                f'hidden_states and target_features must share leading dimensions, '
                f'got {tuple(hidden_states.shape)} and {tuple(target_features.shape)}. '
                'Reshape or interpolate the encoder features to match the DiT token grid.'
            )
        if target_features.shape[-1] != self.z_dim:
            raise ValueError(
                f'target_features must have feature dimension {self.z_dim}, '
                f'got {tuple(target_features.shape)}'
            )
        projected = self.projector(hidden_states)
        loss = repa_loss(projected, target_features)
        return LossOutput(loss=loss)


__all__ = ['REPAProjector', 'repa_loss', 'REPALoss']
