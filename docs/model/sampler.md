# Sampler Documentation

## Overview

`codon/sampler/` contains pure sampling utilities for diffusion and flow-matching
models: noise schedules, DDPM, DDIM, flow matching (Euler), and classifier-free guidance
(CFG). Samplers are plain PyTorch objects with no training logic and no dependency on a
particular model class: they call `model(x, t, **cond_kwargs)` and interpret the first
`C` output channels as epsilon (DDPM/DDIM) or velocity (flow matching). With models
built with `learn_sigma=True` (output `2C` channels), the extra channels are treated as
log-variance logits and are ignored by DDIM / flow matching.

## Classes / Functions

### DiffusionSchedule

```python
class DiffusionSchedule:
    def __init__(self, num_train_timesteps=1000, beta_schedule='linear',
                 beta_start=1e-4, beta_end=0.02, device=None)
```

`beta_schedule` is one of `'linear'`, `'scaled_linear'`, `'cosine'` (cosine uses
`beta_start` as the effective minimum clip for the first steps). Attributes:
`betas`, `alphas`, `alphas_cumprod`, `alphas_cumprod_prev`, `sqrt_alphas_cumprod`,
`sqrt_one_minus_alphas_cumprod`, `sqrt_recip_alphas_cumprod`,
`sqrt_recipm1_alphas_cumprod`, `posterior_variance`, `posterior_log_variance_clipped`,
`posterior_mean_coef1`, `posterior_mean_coef2`. All derived values are computed in
float64 and stored as float32 to avoid the t=0 cancellation in `1 - alphas_cumprod`.

Methods:

- `to(device)` — move all schedule tensors.
- `q_sample(x_start, t, noise=None, generator=None)` — `x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps`.
- `predict_x0_from_eps(x_t, t, eps)` / `predict_eps_from_x0(x_t, t, x0)`.
- `extract(values, t, x_shape)`, `make_beta_schedule(...)`, `broadcast_timestep(t, batch_size, device, dtype)` are also exported as helpers.

### DDPMSampler

```python
class DDPMSampler:
    def __init__(self, num_train_timesteps=1000, beta_schedule='linear',
                 beta_start=1e-4, beta_end=0.02, schedule=None, device=None)
    def step(self, x_t, t, model_output, clip_denoised=True, generator=None)
    def sample(self, model, shape, cond_kwargs=None, guidance_scale=1.0,
               uncond_kwargs=None, generator=None, device=None, dtype=None,
               clip_denoised=True, timesteps=None)
```

`step` splits `model_output` into epsilon (and variance if `2C`), predicts `x0`, clips
it, and samples the posterior step (no noise at `t=0`). `sample` runs a full reverse
loop from `timesteps` (defaults to `T-1, ..., 0`) starting from Gaussian noise, under
`torch.no_grad()`.

### DDIMSampler

```python
class DDIMSampler:
    def __init__(self, num_train_timesteps=1000, beta_schedule='linear',
                 beta_start=1e-4, beta_end=0.02, schedule=None, device=None)
    def step(self, x_t, t, t_prev, model_output, eta=0.0,
             clip_denoised=True, generator=None)
    def sample(self, model, shape, num_inference_steps=50, eta=0.0,
               cond_kwargs=None, guidance_scale=1.0, uncond_kwargs=None,
               generator=None, device=None, dtype=None,
               clip_denoised=True, timesteps=None)
```

`eta=0` is deterministic DDIM; `eta=1` recovers DDPM-like stochastic sampling. A
negative `t_prev` marks the final step (`alpha_bar_prev = 1`, output is `x0`). `sample`
builds a descending timestep grid with `num_inference_steps` points, rounded to integers
and deduplicated (or uses the provided `timesteps`).

### FlowMatchingSampler

```python
class FlowMatchingSampler:
    def interpolate(self, x0, noise=None, t=None, generator=None)
    def step(self, x_t, t, model_output, dt)
    def sample(self, model, shape, num_inference_steps=50, cond_kwargs=None,
               guidance_scale=1.0, uncond_kwargs=None, generator=None,
               device=None, dtype=None)
```

Convention: data `x0` at `t = 0`, noise `x1` at `t = 1`,
`x_t = (1 - t) x0 + t * noise`; the model predicts the velocity
`v = noise - x0` (`interpolate` returns `(x_t, v)`). `sample` integrates from noise at
`t = 1` to data at `t = 0` with Euler steps (`x <- x + dt * v`, `dt = -1 / num_steps`).
For a `DiT` trained on flow time in `[0, 1]`, set `time_scale=1000.0` in the model.

### Classifier-Free Guidance

```python
def classifier_free_guidance(model, x, t, cond_kwargs=None, guidance_scale=1.0,
                             uncond_kwargs=None)
def split_model_output(model_output, x)
```

The conditional pass runs once with `cond_kwargs`; when `guidance_scale != 1.0` the
unconditional pass runs with `uncond_kwargs` (default `{'drop_condition': True}`).

```
output = output_uncond + guidance_scale * (output_cond - output_uncond)
```

If the model predicts log-variance (output channels `2C`), guidance is applied to the
first `C` channels and the conditional log-variance logits are kept. `guidance_scale=1.0`
returns the conditional output without a second forward pass.

## Example Usage

```python
import torch
from codon.impl import DiT
from codon.sampler import DDIMSampler, DDPMSampler, FlowMatchingSampler, DiffusionSchedule

# --- DDPM / DDIM (noise prediction) ---
model = DiT(hidden_size=128, depth=2, num_heads=4, in_channels=1, out_channels=1,
            input_dim=1, patch_size=4)
ddim = DDIMSampler(num_train_timesteps=1000)
x = ddim.sample(model, (2, 1, 100), num_inference_steps=50, eta=0.0)
print(x.shape)                              # [2, 1, 100]

ddpm = DDPMSampler(num_train_timesteps=1000)
x = ddpm.sample(model, (2, 1, 100), cond_kwargs={}, guidance_scale=3.0)

# --- Flow matching (velocity prediction) ---
flow = FlowMatchingSampler()
x = flow.sample(model, (2, 1, 100), num_inference_steps=30,
                guidance_scale=3.0, uncond_kwargs={'drop_condition': True})
```

Training targets:

- DDPM / DDIM: `t = torch.randint(0, T, (B,))`, `x_t = schedule.q_sample(x0, t)`,
  target `eps`; loss `mse(model(x_t, t, **cond), eps)`.
- Flow matching: `t = torch.rand(B)`,
  `x_t, v = FlowMatchingSampler().interpolate(x0, noise=eps, t=t)`,
  loss `mse(model(x_t, t * 1000, **cond), v)` for a model with `time_scale=1000`.
