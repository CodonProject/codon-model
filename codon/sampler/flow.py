from typing import Dict, Sequence, Union
import torch
from .base import randn_tensor
from .cfg import classifier_free_guidance, split_model_output


class FlowMatchingSampler:
    '''
    Rectified-flow / flow-matching sampler.

    Convention: clean data ``x_0`` lives at ``t = 0`` and noise ``x_1 ~ N(0, I)``
    at ``t = 1``. The straight path is

        x_t = (1 - t) * x_0 + t * x_1,    velocity v = dx_t/dt = x_1 - x_0.

    The DiT model predicts the velocity ``v`` (configure it with a timestep
    embedding suited to t in [0, 1], e.g. ``DiT(..., time_scale=1000)``).
    Sampling integrates the ODE backwards from ``t = 1`` (noise) to ``t = 0``
    (data) with Euler steps:

        x <- x - (1 / N) * v(x, t).

    Training uses :meth:`interpolate` to build ``(x_t, v_target)``.
    '''

    def __init__(self):
        pass

    def interpolate(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor = None,
        t: Union[torch.Tensor, float] = None,
        generator=None,
    ):
        '''
        Build a flow-matching training pair.

        Args:
            x0 (torch.Tensor): Clean data ``[B, ...]``.
            noise (torch.Tensor, optional): Gaussian noise ``x_1``; sampled if None.
            t (torch.Tensor | float, optional): ``[B]`` or scalar times in [0, 1];
                uniform random per sample if None.
            generator (torch.Generator, optional): Generator for noise / t sampling.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: ``(x_t, target_velocity)`` where
            ``x_t = (1 - t) * x0 + t * noise`` and ``target_velocity = noise - x0``.
        '''
        if noise is None:
            noise = randn_tensor(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
        else:
            noise = noise.to(device=x0.device, dtype=x0.dtype)
        batch = x0.shape[0]
        if t is None:
            t = torch.rand(batch, generator=generator, device=x0.device, dtype=torch.float32)
        else:
            t = torch.as_tensor(t, device=x0.device, dtype=torch.float32)
            if t.ndim == 0:
                t = t.expand(batch)
            t = t.reshape(-1)
            if t.numel() == 1 and batch > 1:
                t = t.expand(batch)
            if t.numel() != batch:
                raise ValueError(f'Expected 1 or {batch} times, got {t.numel()}')
        t_view = t.reshape(batch, *([1] * (x0.ndim - 1))).to(dtype=x0.dtype)
        x_t = (1.0 - t_view) * x0 + t_view * noise
        target = noise - x0
        return x_t, target

    def step(
        self,
        x_t: torch.Tensor,
        t,
        model_output: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        '''
        One Euler step ``x_{t+dt} = x_t + dt * v``.

        Args:
            x_t (torch.Tensor): Current sample.
            t: Current time(s) (included for API symmetry; velocity is already
                evaluated by the model at ``t``).
            model_output (torch.Tensor): Model velocity prediction
                (``[B, C, ...]`` or ``[B, 2C, ...]`` where only the first C
                channels are used).
            dt (float): Step size (negative when integrating from t=1 to t=0).
        '''
        v, _ = split_model_output(model_output, x_t)
        return x_t + dt * v.to(dtype=x_t.dtype)

    def sample(
        self,
        model,
        shape: Sequence[int],
        num_inference_steps: int = 50,
        cond_kwargs: Dict = None,
        guidance_scale: float = 1.0,
        uncond_kwargs: Dict = None,
        generator=None,
        device=None,
        dtype: torch.dtype = None,
    ) -> torch.Tensor:
        '''
        Sample by integrating the learned velocity field from t=1 to t=0.

        Args:
            model: Velocity model ``model(x, t, **cond_kwargs)`` with t in [0, 1].
            shape (Sequence[int]): Sample shape, e.g. ``(B, C, H, W)``.
            num_inference_steps (int): Number of Euler steps (>= 1).
            cond_kwargs (dict, optional): Conditioning kwargs for CFG / model.
            guidance_scale (float): CFG scale (1.0 = no CFG).
            uncond_kwargs (dict, optional): Unconditional branch kwargs.
            generator (torch.Generator, optional): Generator for initial noise.
            device (optional): Sample device; defaults to the model's device.
            dtype (torch.dtype, optional): Sample dtype; defaults to the model's dtype.

        Returns:
            torch.Tensor: Samples approximating data at t=0, shape ``[B, ...]``.
        '''
        if num_inference_steps <= 0:
            raise ValueError('num_inference_steps must be positive')
        param = next(iter(model.parameters()), None)
        if device is None:
            device = param.device if param is not None else torch.device('cpu')
        if dtype is None:
            dtype = param.dtype if param is not None else torch.float32

        x = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        dt = -1.0 / num_inference_steps
        with torch.no_grad():
            for i in range(num_inference_steps):
                t_val = 1.0 - i / num_inference_steps
                t = torch.full((shape[0],), t_val, device=device, dtype=torch.float32)
                out = classifier_free_guidance(
                    model, x, t,
                    cond_kwargs=cond_kwargs,
                    guidance_scale=guidance_scale,
                    uncond_kwargs=uncond_kwargs,
                )
                x = self.step(x, t, out, dt=dt)
        return x
