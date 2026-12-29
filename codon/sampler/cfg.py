from typing import Dict
import torch


def split_model_output(model_output: torch.Tensor, x: torch.Tensor):
    '''
    Split a model prediction into (prediction, variance_logits).

    DiT with ``learn_sigma=True`` predicts ``[B, 2C, ...]``: the first C
    channels are the noise / velocity and the rest are variance logits.

    Returns:
        Tuple[torch.Tensor, Optional[torch.Tensor]]: ``(eps_or_v, log_var)``.
        ``log_var`` is None when the model predicts a single C-channel output.
    '''
    if model_output.ndim != x.ndim:
        raise ValueError(
            f'model_output ndim ({model_output.ndim}) must match x ndim ({x.ndim})'
        )
    channels = x.shape[1]
    out_channels = model_output.shape[1]
    if out_channels == channels:
        return model_output, None
    if out_channels == 2 * channels:
        return model_output[:, :channels], model_output[:, channels:]
    raise ValueError(
        f'model_output has {out_channels} channels; expected {channels} '
        f'(or {2 * channels} with learn_sigma)'
    )


def classifier_free_guidance(
    model,
    x: torch.Tensor,
    t,
    cond_kwargs: Dict = None,
    guidance_scale: float = 1.0,
    uncond_kwargs: Dict = None,
) -> torch.Tensor:
    '''
    Classifier-free guidance (CFG) for a DiT-like denoiser.

    Computes ``out = out_uncond + guidance_scale * (out_cond - out_uncond)``.
    When the model emits variance logits (``learn_sigma``), the variance part
    is taken from the conditional pass and only the prediction channels are
    guided.

    Args:
        model: Callable ``model(x, t, **kwargs)`` returning the prediction
            (optionally ``[B, 2C, ...]`` with variance logits).
        x (torch.Tensor): Current noisy sample.
        t: Timestep / flow time passed to the model.
        cond_kwargs (dict, optional): Conditioning kwargs for the conditional
            pass, e.g. ``{'y': y, 'cond': c, 'context': ctx, 'context_mask': mask}``.
        guidance_scale (float): CFG scale ``w``. ``w == 1.0`` returns the
            conditional output (a single forward pass, no uncond branch).
            ``w == 0.0`` gives the unconditional output.
        uncond_kwargs (dict, optional): Kwargs for the unconditional pass.
            Defaults to ``{'drop_condition': True}`` (all conditioning null).

    Returns:
        torch.Tensor: Guided model output with the same shape as the
        conditional pass.
    '''
    cond_kwargs = dict(cond_kwargs or {})
    out_cond = model(x, t, **cond_kwargs)
    if guidance_scale == 1.0:
        return out_cond

    if uncond_kwargs is None:
        uncond_kwargs = {'drop_condition': True}
    out_uncond = model(x, t, **dict(uncond_kwargs))
    if out_uncond.shape != out_cond.shape:
        raise ValueError(
            f'CFG branch shapes differ: cond {tuple(out_cond.shape)} vs '
            f'uncond {tuple(out_uncond.shape)}'
        )

    eps_cond, log_var_cond = split_model_output(out_cond, x)
    eps_uncond, _ = split_model_output(out_uncond, x)
    eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
    if log_var_cond is not None:
        return torch.cat([eps, log_var_cond], dim=1)
    return eps
