from typing import Sequence, Union
import torch
import math


def randn_tensor(shape, generator=None, device=None, dtype: torch.dtype = torch.float32):
    '''
    Create a standard normal tensor on ``device``.

    When ``generator`` lives on a different device than the target (e.g. a CPU
    generator used for a CUDA model), the noise is drawn on the generator's
    device and moved afterwards so sampling stays deterministic.
    '''
    if device is None:
        device = generator.device if generator is not None else torch.device('cpu')
    if generator is not None and generator.device != torch.device(device):
        return torch.randn(shape, generator=generator, device=generator.device, dtype=dtype).to(device)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def make_beta_schedule(
    num_train_timesteps: int = 1000,
    beta_schedule: str = 'linear',
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    '''
    Build the forward-process beta schedule.

    Args:
        num_train_timesteps (int): Number of diffusion steps T.
        beta_schedule (str): 'linear', 'scaled_linear' (DDPM++ / cosine-like
            range [beta_start, beta_end] scaled by T/1000), or 'cosine'.
        beta_start (float): First beta (linear / scaled_linear).
        beta_end (float): Last beta (linear / scaled_linear).

    Returns:
        torch.Tensor: ``[T]`` float32 betas.
    '''
    # Build the schedule in float64 and return float32: the time.timestep-0
    # posterior coefficients of DDPM are ratios of differences of cumulative
    # products and lose precision badly if computed in float32 directly.
    if beta_schedule == 'linear':
        return torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float64).to(torch.float32)
    if beta_schedule == 'scaled_linear':
        return (torch.linspace(
            beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps, dtype=torch.float64
        ) ** 2).to(torch.float32)
    if beta_schedule == 'cosine':
        s = 0.008
        t = torch.linspace(0, num_train_timesteps, num_train_timesteps + 1, dtype=torch.float64) / num_train_timesteps
        alphas_cumprod = torch.cos(((t + s) / (1 + s)) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(min=1e-4, max=0.999).to(torch.float32)
    raise ValueError(f'Unknown beta_schedule: {beta_schedule}')


def extract(values: torch.Tensor, timesteps: torch.Tensor, x_shape: Sequence[int]) -> torch.Tensor:
    '''
    Gather ``values[timesteps]`` and reshape for broadcasting against ``x_shape``.

    Args:
        values (torch.Tensor): ``[T]`` schedule tensor.
        timesteps (torch.Tensor): ``[B]`` integer timestep indices.
        x_shape (Sequence[int]): Target tensor shape ``[B, C, ...]``.

    Returns:
        torch.Tensor: ``[B, 1, 1, ...]`` (or ``[B, 1]`` for 2D x_shape).
    '''
    out = values.gather(0, timesteps).to(dtype=torch.float32)
    return out.reshape(timesteps.shape[0], *([1] * (len(x_shape) - 1)))


def broadcast_timestep(
    t: Union[int, float, torch.Tensor],
    batch_size: int,
    device=None,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    '''Normalize a scalar / [B] timestep argument to a ``[B]`` tensor on device.'''
    if isinstance(t, torch.Tensor):
        out = t.to(device=device, dtype=dtype)
        if out.ndim == 0:
            out = out.expand(batch_size)
        out = out.reshape(-1)
        if out.numel() == 1 and batch_size > 1:
            out = out.expand(batch_size)
        if out.numel() != batch_size:
            raise ValueError(f'Expected 1 or {batch_size} timesteps, got {out.numel()}')
        return out
    return torch.full((batch_size,), t, device=device, dtype=dtype)


class DiffusionSchedule:
    '''
    DDPM variance-preserving forward schedule.

    betas[t] is the noise added between t-1 and t (t in [0, T-1]); ``alphas_cumprod[t]``
    is the cumulative product of ``1 - beta`` up to t, so

        x_t = sqrt(alphas_cumprod[t]) * x_0 + sqrt(1 - alphas_cumprod[t]) * eps.

    All schedule tensors are float32 and live on the schedule's device.
    '''

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_schedule: str = 'linear',
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device=None,
    ):
        '''
        Args:
            num_train_timesteps (int): Number of diffusion steps T.
            beta_schedule (str): 'linear', 'scaled_linear' or 'cosine'.
            beta_start (float): Start beta for linear/scaled_linear schedules.
            beta_end (float): End beta for linear/scaled_linear schedules.
            device (optional): Device of the schedule tensors.
        '''
        self.num_train_timesteps = int(num_train_timesteps)
        self.beta_schedule = beta_schedule
        self.beta_start = beta_start
        self.beta_end = beta_end

        betas = make_beta_schedule(
            self.num_train_timesteps, beta_schedule, beta_start, beta_end
        ).to(torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]], dim=0
        )
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        )

        def f32(t):
            return t.to(torch.float32)

        self.betas = f32(betas)
        self.alphas = f32(alphas)
        self.alphas_cumprod = f32(alphas_cumprod)
        self.alphas_cumprod_prev = f32(alphas_cumprod_prev)
        self.sqrt_alphas_cumprod = f32(torch.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = f32(torch.sqrt(1.0 - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = f32(torch.sqrt(1.0 / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = f32(torch.sqrt(1.0 / alphas_cumprod - 1.0))
        self.posterior_variance = f32(posterior_variance)
        self.posterior_log_variance_clipped = f32(torch.log(posterior_variance.clamp(min=1e-20)))
        self.posterior_mean_coef1 = f32(posterior_mean_coef1)
        self.posterior_mean_coef2 = f32(posterior_mean_coef2)
        if device is not None:
            self.to(device)

    @property
    def device(self):
        return self.betas.device

    def to(self, device):
        '''Move all schedule tensors to ``device`` (in place) and return self.'''
        for name in (
            'betas', 'alphas', 'alphas_cumprod', 'alphas_cumprod_prev',
            'sqrt_alphas_cumprod', 'sqrt_one_minus_alphas_cumprod',
            'sqrt_recip_alphas_cumprod', 'sqrt_recipm1_alphas_cumprod',
            'posterior_variance', 'posterior_log_variance_clipped',
            'posterior_mean_coef1', 'posterior_mean_coef2',
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def _check_t(self, t: torch.Tensor):
        if t.numel() and ((t < 0).any() or (t >= self.num_train_timesteps).any()):
            raise ValueError(
                f'timesteps must be in [0, {self.num_train_timesteps - 1}]'
            )

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: Union[int, torch.Tensor],
        noise: torch.Tensor = None,
        generator=None,
    ) -> torch.Tensor:
        '''
        Forward noising: ``x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise``.

        Args:
            x_start (torch.Tensor): Clean data ``x_0``, shape ``[B, ...]``.
            t (int | torch.Tensor): Scalar or ``[B]`` timesteps.
            noise (torch.Tensor, optional): Noise; sampled if None.
            generator (torch.Generator, optional): Generator used to sample noise.
        '''
        t = broadcast_timestep(t, x_start.shape[0], device=x_start.device)
        self._check_t(t)
        if noise is None:
            noise = randn_tensor(x_start.shape, generator=generator, device=x_start.device, dtype=x_start.dtype)
        else:
            noise = noise.to(device=x_start.device, dtype=x_start.dtype)
        sqrt_alpha = extract(self.sqrt_alphas_cumprod.to(x_start.device), t, x_start.shape).to(x_start.dtype)
        sqrt_one_minus = extract(self.sqrt_one_minus_alphas_cumprod.to(x_start.device), t, x_start.shape).to(x_start.dtype)
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    def predict_x0_from_eps(
        self,
        x_t: torch.Tensor,
        t: Union[int, torch.Tensor],
        eps: torch.Tensor,
    ) -> torch.Tensor:
        '''Recover ``x_0`` from ``x_t`` and predicted noise ``eps``.'''
        t = broadcast_timestep(t, x_t.shape[0], device=x_t.device)
        self._check_t(t)
        sqrt_recip = extract(self.sqrt_recip_alphas_cumprod.to(x_t.device), t, x_t.shape).to(x_t.dtype)
        sqrt_recipm1 = extract(self.sqrt_recipm1_alphas_cumprod.to(x_t.device), t, x_t.shape).to(x_t.dtype)
        return sqrt_recip * x_t - sqrt_recipm1 * eps.to(dtype=x_t.dtype)

    def predict_eps_from_x0(
        self,
        x_t: torch.Tensor,
        t: Union[int, torch.Tensor],
        x0: torch.Tensor,
    ) -> torch.Tensor:
        '''Recover noise ``eps`` from ``x_t`` and ``x_0``.'''
        t = broadcast_timestep(t, x_t.shape[0], device=x_t.device)
        self._check_t(t)
        sqrt_alpha = extract(self.sqrt_alphas_cumprod.to(x_t.device), t, x_t.shape).to(x_t.dtype)
        sqrt_one_minus = extract(self.sqrt_one_minus_alphas_cumprod.to(x_t.device), t, x_t.shape).to(x_t.dtype)
        return (x_t - sqrt_alpha * x0.to(dtype=x_t.dtype)) / sqrt_one_minus
