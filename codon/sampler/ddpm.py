from typing import Dict, Sequence
import torch
from .base import DiffusionSchedule, broadcast_timestep, extract, randn_tensor
from .cfg import classifier_free_guidance, split_model_output


class DDPMSampler:
    '''
    Denoising Diffusion Probabilistic Model (DDPM) sampler.

    Training: use ``schedule.q_sample(x0, t)`` to noise data and the DiT model
    to predict the noise ``eps``; with ``learn_sigma=True`` the model output is
    split into ``(eps, log_var)``.

    Sampling: ``sample()`` runs the reverse process from ``t = T-1`` down to 0
    using the DDPM posterior mean and variance. With ``guidance_scale > 1``
    classifier-free guidance is applied at every step.
    '''

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_schedule: str = 'linear',
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: DiffusionSchedule = None,
        device=None,
    ):
        '''
        Args:
            num_train_timesteps (int): Number of diffusion steps T.
            beta_schedule (str): 'linear', 'scaled_linear' or 'cosine'.
            beta_start (float): Start beta for linear/scaled_linear schedules.
            beta_end (float): End beta for linear/scaled_linear schedules.
            schedule (DiffusionSchedule, optional): Use an existing schedule
                instead of constructing one from the arguments above.
            device (optional): Device of the schedule tensors.
        '''
        if schedule is not None:
            self.schedule = schedule
        else:
            self.schedule = DiffusionSchedule(
                num_train_timesteps=num_train_timesteps,
                beta_schedule=beta_schedule,
                beta_start=beta_start,
                beta_end=beta_end,
                device=device,
            )
        self.num_train_timesteps = self.schedule.num_train_timesteps

    def q_sample(self, x_start, t, noise=None, generator=None):
        '''Forward noising ``x_t`` from clean ``x_start`` at timestep ``t``.'''
        return self.schedule.q_sample(x_start, t, noise=noise, generator=generator)

    def predict_x0_from_eps(self, x_t, t, eps):
        '''Recover ``x_0`` from ``x_t`` and predicted noise ``eps``.'''
        return self.schedule.predict_x0_from_eps(x_t, t, eps)

    def step(
        self,
        x_t: torch.Tensor,
        t,
        model_output: torch.Tensor,
        clip_denoised: bool = True,
        generator=None,
    ) -> torch.Tensor:
        '''
        One DDPM reverse step from ``x_t`` at timestep ``t`` to ``x_{t-1}``.

        Args:
            x_t (torch.Tensor): Noisy sample ``[B, ...]``.
            t (int | torch.Tensor): Scalar or ``[B]`` timesteps.
            model_output (torch.Tensor): Model prediction (``[B, C, ...]`` noise
                or ``[B, 2C, ...]`` noise + variance logits).
            clip_denoised (bool): Clamp predicted ``x_0`` to [-1, 1].
            generator (torch.Generator, optional): Generator for posterior noise.

        Returns:
            torch.Tensor: ``x_{t-1}`` (for t=0, the predicted clean sample).
        '''
        device = x_t.device
        t = broadcast_timestep(t, x_t.shape[0], device=device)
        self.schedule._check_t(t)
        eps, _ = split_model_output(model_output, x_t)
        eps = eps.to(dtype=x_t.dtype)
        x0 = self.schedule.predict_x0_from_eps(x_t, t, eps)
        if clip_denoised:
            x0 = x0.clamp(-1.0, 1.0)

        coef1 = extract(self.schedule.posterior_mean_coef1.to(device), t, x_t.shape).to(x_t.dtype)
        coef2 = extract(self.schedule.posterior_mean_coef2.to(device), t, x_t.shape).to(x_t.dtype)
        mean = coef1 * x0 + coef2 * x_t

        variance = extract(self.schedule.posterior_variance.to(device), t, x_t.shape).to(x_t.dtype)
        noise = randn_tensor(x_t.shape, generator=generator, device=device, dtype=x_t.dtype)
        nonzero = (t > 0).to(x_t.dtype).reshape(t.shape[0], *([1] * (x_t.ndim - 1)))
        return mean + torch.sqrt(variance.clamp(min=0.0)) * noise * nonzero

    def sample(
        self,
        model,
        shape: Sequence[int],
        cond_kwargs: Dict = None,
        guidance_scale: float = 1.0,
        uncond_kwargs: Dict = None,
        generator=None,
        device=None,
        dtype: torch.dtype = None,
        clip_denoised: bool = True,
        timesteps: Sequence[int] = None,
    ) -> torch.Tensor:
        '''
        Sample from pure noise by running the reverse DDPM chain.

        Args:
            model: Denoiser ``model(x, t, **cond_kwargs)``.
            shape (Sequence[int]): Sample shape, e.g. ``(B, C, H, W)``.
            cond_kwargs (dict, optional): Conditioning kwargs for CFG / model.
            guidance_scale (float): CFG scale (1.0 = no CFG).
            uncond_kwargs (dict, optional): Unconditional branch kwargs
                (defaults to ``{'drop_condition': True}``).
            generator (torch.Generator, optional): Generator for initial noise
                and per-step posterior noise.
            device (optional): Sample device; defaults to the model's device.
            dtype (torch.dtype, optional): Sample dtype; defaults to the model's dtype.
            clip_denoised (bool): Clamp predicted ``x_0`` to [-1, 1].
            timesteps (Sequence[int], optional): Custom descending timesteps;
                defaults to ``T-1, T-2, ..., 0``.

        Returns:
            torch.Tensor: Samples ``[B, ...]``.
        '''
        param = next(iter(model.parameters()), None)
        if device is None:
            device = param.device if param is not None else torch.device('cpu')
        if dtype is None:
            dtype = param.dtype if param is not None else torch.float32
        if timesteps is None:
            timesteps = range(self.num_train_timesteps - 1, -1, -1)
        x = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        with torch.no_grad():
            for t_val in timesteps:
                t = torch.full((shape[0],), int(t_val), device=device, dtype=torch.long)
                out = classifier_free_guidance(
                    model, x, t,
                    cond_kwargs=cond_kwargs,
                    guidance_scale=guidance_scale,
                    uncond_kwargs=uncond_kwargs,
                )
                x = self.step(x, t, out, clip_denoised=clip_denoised, generator=generator)
        return x
