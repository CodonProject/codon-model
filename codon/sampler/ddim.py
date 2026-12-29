from typing import Dict, Sequence
import torch
from .base import DiffusionSchedule, broadcast_timestep, extract, randn_tensor
from .cfg import classifier_free_guidance, split_model_output


class DDIMSampler:
    '''
    Denoising Diffusion Implicit Model (DDIM) sampler.

    Uses the same forward schedule (``DiffusionSchedule``) and noise-prediction
    model as :class:`DDPMSampler`, but the reverse step is deterministic for
    ``eta = 0`` and can skip timesteps (``num_inference_steps`` < T), trading
    quality for speed.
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
            schedule (DiffusionSchedule, optional): Use an existing schedule.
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
        t_prev,
        model_output: torch.Tensor,
        eta: float = 0.0,
        clip_denoised: bool = True,
        generator=None,
    ) -> torch.Tensor:
        '''
        One DDIM reverse step from timestep ``t`` to ``t_prev``.

        Args:
            x_t (torch.Tensor): Noisy sample ``[B, ...]``.
            t (int | torch.Tensor): Scalar or ``[B]`` current timesteps.
            t_prev (int | torch.Tensor): Scalar or ``[B]`` previous timesteps;
                negative values mean ``t_prev = -1`` (final step returning ``x_0``).
            model_output (torch.Tensor): ``[B, C, ...]`` noise prediction or
                ``[B, 2C, ...]`` noise + variance logits.
            eta (float): Stochasticity in [0, 1]; 0 = deterministic DDIM,
                1 = DDPM-like.
            clip_denoised (bool): Clamp predicted ``x_0`` to [-1, 1].
            generator (torch.Generator, optional): Generator for the eta noise.

        Returns:
            torch.Tensor: ``x_{t_prev}`` (``x_0`` when ``t_prev = -1``).
        '''
        device = x_t.device
        batch = x_t.shape[0]
        t = broadcast_timestep(t, batch, device=device)
        self.schedule._check_t(t)
        if isinstance(t_prev, torch.Tensor):
            t_prev = t_prev.to(device=device, dtype=torch.long).reshape(-1)
            if t_prev.numel() == 1 and batch > 1:
                t_prev = t_prev.expand(batch)
        else:
            t_prev = torch.full((batch,), int(t_prev), device=device, dtype=torch.long)

        eps, _ = split_model_output(model_output, x_t)
        eps = eps.to(dtype=x_t.dtype)
        x0 = self.schedule.predict_x0_from_eps(x_t, t, eps)
        if clip_denoised:
            x0 = x0.clamp(-1.0, 1.0)

        a_t = extract(self.schedule.alphas_cumprod.to(device), t, x_t.shape).to(x_t.dtype)
        t_prev_clamped = t_prev.clamp(min=0)
        a_prev = extract(
            self.schedule.alphas_cumprod.to(device), t_prev_clamped, x_t.shape
        ).to(x_t.dtype)
        a_prev = torch.where(
            (t_prev < 0).reshape(batch, *([1] * (x_t.ndim - 1))),
            torch.ones_like(a_prev),
            a_prev,
        )

        # sigma_t = eta * sqrt((1 - a_prev) / (1 - a_t)) * sqrt(1 - a_t / a_prev)
        sigma = eta * torch.sqrt(
            ((1.0 - a_prev) / (1.0 - a_t)).clamp(min=0.0)
        ) * torch.sqrt((1.0 - a_t / a_prev).clamp(min=0.0))
        c = torch.sqrt((1.0 - a_prev - sigma ** 2).clamp(min=0.0))

        x_prev = torch.sqrt(a_prev) * x0 + c * eps
        if eta > 0:
            noise = randn_tensor(x_t.shape, generator=generator, device=device, dtype=x_t.dtype)
            x_prev = x_prev + sigma * noise
        return x_prev

    def sample(
        self,
        model,
        shape: Sequence[int],
        num_inference_steps: int = 50,
        eta: float = 0.0,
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
        Sample with DDIM by running a descending subset of the training schedule.

        Args:
            model: Denoiser ``model(x, t, **cond_kwargs)``.
            shape (Sequence[int]): Sample shape, e.g. ``(B, C, H, W)``.
            num_inference_steps (int): Number of sampling steps (must be <= T).
            eta (float): Stochasticity (0 = deterministic DDIM).
            cond_kwargs (dict, optional): Conditioning kwargs for CFG / model.
            guidance_scale (float): CFG scale (1.0 = no CFG).
            uncond_kwargs (dict, optional): Unconditional branch kwargs.
            generator (torch.Generator, optional): Generator for reproducibility.
            device (optional): Sample device; defaults to the model's device.
            dtype (torch.dtype, optional): Sample dtype; defaults to the model's dtype.
            clip_denoised (bool): Clamp predicted ``x_0`` to [-1, 1].
            timesteps (Sequence[int], optional): Explicit descending timesteps;
                overrides ``num_inference_steps``.

        Returns:
            torch.Tensor: Samples ``[B, ...]``.
        '''
        param = next(iter(model.parameters()), None)
        if device is None:
            device = param.device if param is not None else torch.device('cpu')
        if dtype is None:
            dtype = param.dtype if param is not None else torch.float32

        if timesteps is None:
            if num_inference_steps <= 0:
                raise ValueError('num_inference_steps must be positive')
            if num_inference_steps > self.num_train_timesteps:
                raise ValueError(
                    f'num_inference_steps ({num_inference_steps}) must be <= '
                    f'T ({self.num_train_timesteps})'
                )
            if num_inference_steps == 1:
                timesteps = [self.num_train_timesteps - 1]
            else:
                ts = torch.linspace(
                    self.num_train_timesteps - 1, 0, num_inference_steps
                ).round().long().tolist()
                # Deduplicate while preserving the descending order.
                timesteps = []
                for tv in ts:
                    if not timesteps or timesteps[-1] != tv:
                        timesteps.append(tv)
        else:
            timesteps = [int(v) for v in timesteps]

        x = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        with torch.no_grad():
            for i, t_val in enumerate(timesteps):
                t_prev_val = timesteps[i + 1] if i + 1 < len(timesteps) else -1
                t = torch.full((shape[0],), int(t_val), device=device, dtype=torch.long)
                out = classifier_free_guidance(
                    model, x, t,
                    cond_kwargs=cond_kwargs,
                    guidance_scale=guidance_scale,
                    uncond_kwargs=uncond_kwargs,
                )
                x = self.step(
                    x, t, t_prev_val, out,
                    eta=eta,
                    clip_denoised=clip_denoised,
                    generator=generator,
                )
        return x
