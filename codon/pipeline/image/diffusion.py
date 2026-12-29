from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
import math

from codon.impl import DINOv3ViT, DiT
from codon.loss.repa import REPALoss
from codon.pipeline.image.common import (
    ImagePipelineBase,
    build_autoencoder_model,
    config_value_to_plain,
    get_batch_images_labels,
)
from codon.pipeline.image.config import ImageDiffusionConfig
from codon.sampler import DDPMSampler, FlowMatchingSampler, classifier_free_guidance
from codon.sampler.base import randn_tensor


class ImageDiffusionPipeline(ImagePipelineBase):
    '''Image diffusion training pipeline supporting pixel/latent DiT, DDPM/flow matching and REPA.'''

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        config: ImageDiffusionConfig,
        model: Optional[torch.nn.Module] = None,
        autoencoder: Optional[torch.nn.Module] = None,
        callbacks: Optional[List[Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(config, callbacks=callbacks, seed=seed)
        mode = str(config.mode).lower()
        diffusion_type = str(config.diffusion_type).lower()
        if mode not in ('pixel', 'latent'):
            raise ValueError(f"mode must be 'pixel' or 'latent', got {config.mode!r}")
        if diffusion_type not in ('ddpm', 'flow'):
            raise ValueError(f"diffusion_type must be 'ddpm' or 'flow', got {config.diffusion_type!r}")
        if config.value_range != '-11':
            raise ValueError("ImageDiffusionPipeline expects value_range='-11' (images in [-1, 1])")
        self.mode = mode
        self.diffusion_type = diffusion_type

        if mode == 'latent':
            self._autoencoder = (
                autoencoder
                if autoencoder is not None
                else build_autoencoder_model(config.autoencoder_type, config.autoencoder_kwargs)
            )
            latent_channels = getattr(self._autoencoder, 'latent_channels', None)
            if latent_channels is None:
                latent_channels = getattr(self._autoencoder, 'latent_dim', None)
            if latent_channels is None:
                raise ValueError('latent mode requires an autoencoder with latent_channels or latent_dim')
            self._latent_channels = int(latent_channels)
            self._latent_scaling = float(
                config.latent_scaling_factor
                if config.latent_scaling_factor is not None
                else getattr(self._autoencoder, 'scaling_factor', 1.0) or 1.0
            )
            self._ae_downsample = int(getattr(self._autoencoder, 'downsample_factor', 1) or 1)
            dit_in_channels = self._latent_channels
        else:
            self._autoencoder = None
            self._latent_channels = int(config.in_channels)
            self._latent_scaling = 1.0
            self._ae_downsample = 1
            dit_in_channels = int(config.in_channels)

        if model is None:
            dit_kwargs = config_value_to_plain(config.dit_kwargs)
            if not isinstance(dit_kwargs, dict):
                raise TypeError('dit_kwargs must be a mapping')
            dit_kwargs.setdefault('patch_size', int(config.patch_size))
            if dit_kwargs.get('learn_sigma', False):
                raise ValueError('ImageDiffusionPipeline does not support learn_sigma=True')
            if 'in_channels' in dit_kwargs and int(dit_kwargs['in_channels']) != dit_in_channels:
                raise ValueError(
                    f"dit_kwargs in_channels={dit_kwargs['in_channels']} conflicts with expected {dit_in_channels}"
                )
            dit_kwargs['in_channels'] = dit_in_channels
            if 'input_dim' in dit_kwargs and int(dit_kwargs['input_dim']) != 2:
                raise ValueError('ImageDiffusionPipeline only supports input_dim=2 (2D images)')
            dit_kwargs['input_dim'] = 2
            if config.num_classes is not None:
                dit_kwargs['num_classes'] = int(config.num_classes)
                dit_kwargs['class_dropout_prob'] = float(config.class_dropout_prob)
            if 'time_scale' not in dit_kwargs:
                if config.time_scale is not None:
                    dit_kwargs['time_scale'] = float(config.time_scale)
                else:
                    dit_kwargs['time_scale'] = 1000.0 if diffusion_type == 'flow' else 1.0
            model = DiT(**dit_kwargs)
        self._model = model
        self._dit_in_channels = dit_in_channels

        self._repa_weight = float(config.repa_weight or 0.0)
        self._repa_depth = int(config.repa_depth)
        self._repa_encoder: Optional[torch.nn.Module] = None
        self._repa_loss: Optional[REPALoss] = None
        if self._repa_weight > 0:
            if not (1 <= self._repa_depth <= int(getattr(self._model, 'depth', 0))):
                raise ValueError(
                    f'repa_depth must be in [1, depth={getattr(self._model, "depth", 0)}], got {self._repa_depth}'
                )

        if diffusion_type == 'ddpm':
            self._ddpm = DDPMSampler(
                num_train_timesteps=int(config.num_train_timesteps),
                beta_schedule=config.beta_schedule,
                beta_start=float(config.beta_start),
                beta_end=float(config.beta_end),
            )
            self._flow = None
        else:
            self._ddpm = None
            self._flow = FlowMatchingSampler()

    def _build_repa_modules(self) -> None:
        if self._repa_weight <= 0:
            return
        name = str(self.config.repa_encoder).lower()
        kwargs = config_value_to_plain(self.config.repa_encoder_kwargs)
        if not isinstance(kwargs, dict):
            raise TypeError('repa_encoder_kwargs must be a mapping')
        if name in ('dinov3', 'dinov3_vit', 'dinov3vit', 'vit'):
            kwargs.setdefault('img_size', int(self.config.image_size))
            if 'variant' not in kwargs and 'embed_dim' not in kwargs and 'depth' not in kwargs:
                kwargs['variant'] = 'base'
            encoder = DINOv3ViT(**kwargs)
        else:
            raise ValueError(f'unsupported repa_encoder: {self.config.repa_encoder!r}')
        encoder = encoder.to(self.device).eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        self._repa_encoder = encoder
        z_dim = int(getattr(encoder, 'embed_dim', None) or getattr(encoder, 'num_features', 0))
        if z_dim <= 0:
            raise ValueError('REPA encoder must expose embed_dim or num_features')
        self._repa_loss = REPALoss(
            hidden_size=int(self._model.hidden_size),
            z_dim=z_dim,
            projector_dim=int(self.config.repa_projector_dim),
        ).to(self.device)

    def _prepare_setup(self) -> None:
        if self._autoencoder is not None:
            self._autoencoder = self._autoencoder.to(self.device).eval()
            for parameter in self._autoencoder.parameters():
                parameter.requires_grad_(False)
        self._build_repa_modules()

    def _build_optimizers(self):
        named_params = list(self._model.named_parameters())
        if self._repa_loss is not None:
            named_params += [
                (f'repa_loss.{name}', parameter) for name, parameter in self._repa_loss.named_parameters()
            ]
        optimizer = self._make_adamw(named_params)
        scheduler = self._make_scheduler(optimizer)
        schedulers = {'main': scheduler} if scheduler is not None else {}
        return {'main': optimizer}, schedulers

    def _pad_to_multiple(self, x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
        height, width = x.shape[-2:]
        pad_h = (-height) % multiple
        pad_w = (-width) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x, (height, width)

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        if self._autoencoder is None:
            return images
        ae_input = (images + 1.0) * 0.5
        ae_input = ae_input.clamp(0.0, 1.0)
        ae_input, _ = self._pad_to_multiple(ae_input, self._ae_downsample)
        latent = self._autoencoder.encode_latent(ae_input)
        return latent * self._latent_scaling

    def _decode_latents(self, latents: torch.Tensor, image_size: int) -> torch.Tensor:
        if self._autoencoder is None:
            return latents.clamp(-1.0, 1.0)
        decoded = self._autoencoder.decode_latent(latents / self._latent_scaling)
        decoded = decoded[..., :image_size, :image_size]
        return (decoded.clamp(0.0, 1.0) * 2.0 - 1.0).clamp(-1.0, 1.0)

    def _latent_grid(self, image_size: int) -> Tuple[int, int]:
        padded = int(math.ceil(image_size / max(1, self._ae_downsample))) * self._ae_downsample
        return padded // self._ae_downsample, padded // self._ae_downsample

    def _hidden_grid(self, model_input: torch.Tensor) -> Tuple[int, int]:
        height, width = model_input.shape[-2:]
        if int(getattr(self._model, 'input_dim', 2)) == 2:
            patch_h = int(getattr(self._model, 'patch_h', None) or getattr(self._model, 'patch_size', 1))
            patch_w = int(getattr(self._model, 'patch_w', None) or getattr(self._model, 'patch_size', 1))
        else:
            patch_h = patch_w = 1
        return int(math.ceil(height / max(1, patch_h))), int(math.ceil(width / max(1, patch_w)))

    def _repa_target(self, images: torch.Tensor, hidden_grid: Tuple[int, int]) -> torch.Tensor:
        if self._repa_encoder is None:
            raise RuntimeError('REPA encoder is not initialized')
        encoder = self._repa_encoder
        patch_size = getattr(encoder, 'patch_size', 16)
        if isinstance(patch_size, (tuple, list)):
            enc_ph, enc_pw = int(patch_size[0]), int(patch_size[1])
        else:
            enc_ph = enc_pw = int(patch_size)
        x01 = ((images + 1.0) * 0.5).clamp(0.0, 1.0)
        x_pad, _ = self._pad_to_multiple(x01, max(enc_ph, enc_pw))
        mean = torch.tensor(self._IMAGENET_MEAN, device=x_pad.device, dtype=x_pad.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self._IMAGENET_STD, device=x_pad.device, dtype=x_pad.dtype).view(1, 3, 1, 1)
        x_norm = (x_pad - mean) / std
        with torch.no_grad():
            features = encoder.forward_features(x_norm)
            if isinstance(features, dict):
                tokens = features['x_norm_patchtokens']
            else:
                tokens = features
            height, width = x_pad.shape[-2:]
            grid_h = height // enc_ph
            grid_w = width // enc_pw
            tokens = tokens.reshape(tokens.shape[0], grid_h, grid_w, tokens.shape[-1])
            tokens = tokens.permute(0, 3, 1, 2).contiguous()
            if (grid_h, grid_w) != tuple(hidden_grid):
                tokens = F.interpolate(
                    tokens,
                    size=(hidden_grid[0], hidden_grid[1]),
                    mode='bilinear',
                    align_corners=False,
                )
            tokens = tokens.permute(0, 2, 3, 1).reshape(tokens.shape[0], hidden_grid[0] * hidden_grid[1], -1)
        return tokens.detach()

    def _prepare_training_inputs(self, images: torch.Tensor) -> torch.Tensor:
        if self.mode == 'latent':
            with torch.no_grad():
                return self._encode_images(images)
        return images

    def _condition_kwargs(self, labels: Optional[torch.Tensor]) -> Dict[str, Any]:
        if labels is None or int(self.config.num_classes or 0) <= 0:
            return {}
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=self.device)
        return {'y': labels.to(device=self.device).long()}

    def _training_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor],
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = images.shape[0]
        model_input = self._prepare_training_inputs(images)
        noise = randn_tensor(model_input.shape, generator=generator, device=self.device, dtype=model_input.dtype)
        cond_kwargs = self._condition_kwargs(labels)
        hidden_indices = None
        if self._repa_weight > 0:
            hidden_indices = self._repa_depth

        if self.diffusion_type == 'ddpm':
            timesteps = torch.randint(
                0,
                int(self.config.num_train_timesteps),
                (batch_size,),
                device=self.device,
                dtype=torch.long,
            )
            x_t = self._ddpm.q_sample(model_input, timesteps, noise=noise)
            target = noise
            model_t = timesteps
        else:
            times = torch.rand(batch_size, device=self.device, dtype=torch.float32)
            x_t, target = self._flow.interpolate(model_input, noise=noise, t=times)
            model_t = times

        if hidden_indices is not None:
            prediction, hidden = self._model(x_t, model_t, hidden_layer_indices=hidden_indices, **cond_kwargs)
            hidden_grid = self._hidden_grid(model_input)
            repa_target = self._repa_target(images, hidden_grid)
            repa_value = self._repa_loss(hidden, repa_target).loss
        else:
            prediction = self._model(x_t, model_t, **cond_kwargs)
            repa_value = model_input.new_zeros(())

        diffusion_loss = F.mse_loss(prediction, target)
        return diffusion_loss, repa_value

    def train_step(self, batch: Any) -> Dict[str, float]:
        images, labels = get_batch_images_labels(batch)
        images = images.to(self.device, non_blocking=True)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        batch_size = images.shape[0]
        if batch_size == 0:
            raise ValueError('empty batch')
        if labels is not None:
            labels = labels.to(self.device, non_blocking=True).long()
            if labels.ndim > 1:
                labels = labels.reshape(-1)
        accum = max(1, int(getattr(self.config, 'grad_accum_steps', 1) or 1))
        chunk = max(1, (batch_size + accum - 1) // accum)

        self._model.train()
        optimizer = self._optimizers['main']
        optimizer.zero_grad(set_to_none=True)
        metrics = {'loss/train': 0.0, 'loss/diffusion': 0.0, 'loss/repa': 0.0}

        for start in range(0, batch_size, chunk):
            end = min(batch_size, start + chunk)
            weight = float(end - start) / float(batch_size)
            chunk_images = images[start:end]
            chunk_labels = labels[start:end] if labels is not None else None
            diffusion_loss, repa_loss = self._training_loss(chunk_images, chunk_labels)
            total = diffusion_loss + self._repa_weight * repa_loss
            (total * weight).backward()
            metrics['loss/train'] += float(total.detach().item()) * weight
            metrics['loss/diffusion'] += float(diffusion_loss.detach().item()) * weight
            metrics['loss/repa'] += float(repa_loss.detach().item()) * weight

        params = list(self._model.parameters())
        if self._repa_loss is not None:
            params += list(self._repa_loss.parameters())
        self._clip_gradients(params)
        optimizer.step()
        self._step_schedulers()
        self._update_ema()
        metrics['lr'] = self.current_lr
        return metrics

    def evaluate(self, dataset: Optional[Any] = None) -> Dict[str, float]:
        if dataset is None:
            return {}
        was_training = self._model.training
        self._model.eval()
        if self._autoencoder is not None:
            self._autoencoder.eval()
        use_ema = bool(getattr(self.config, 'eval_use_ema', True))
        total_loss = 0.0
        total = 0
        with torch.no_grad(), self._ema_context(use_ema):
            for batch in self._iter_batches(dataset, shuffle=False):
                images, labels = get_batch_images_labels(batch)
                images = images.to(self.device, non_blocking=True)
                if images.ndim == 3:
                    images = images.unsqueeze(0)
                if labels is not None:
                    labels = labels.to(self.device, non_blocking=True).long()
                    if labels.ndim > 1:
                        labels = labels.reshape(-1)
                diffusion_loss, repa_loss = self._training_loss(images, labels)
                loss = diffusion_loss + self._repa_weight * repa_loss
                count = int(images.shape[0])
                total_loss += float(loss.detach().item()) * count
                total += count
        self._model.train(was_training)
        return {'loss/eval': total_loss / max(1, total)}

    def sample(
        self,
        num_samples: int,
        labels: Optional[torch.Tensor] = None,
        guidance_scale: Optional[float] = None,
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        use_ema: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        '''Generate images in [-1, 1] with shape [num_samples, 3, image_size, image_size].'''
        if num_samples <= 0:
            raise ValueError('num_samples must be positive')
        if not self._setup_done:
            self.setup()
        image_size = int(self.config.image_size)
        if device is None:
            device = self.device
        if dtype is None:
            dtype = next(self._model.parameters()).dtype
        if labels is not None:
            labels = torch.as_tensor(labels, device=device).long()
            if labels.ndim == 0:
                labels = labels.expand(num_samples)
            if labels.numel() != num_samples:
                raise ValueError(f'Expected {num_samples} labels, got {labels.numel()}')
            cond_kwargs: Dict[str, Any] = {'y': labels}
            if guidance_scale is None:
                guidance_scale = float(self.config.eval_guidance_scale)
        else:
            cond_kwargs = {}
            guidance_scale = 1.0
        if guidance_scale is None:
            guidance_scale = 1.0

        if self.mode == 'latent':
            latent_h, latent_w = self._latent_grid(image_size)
            shape = (num_samples, self._latent_channels, latent_h, latent_w)
        else:
            shape = (num_samples, int(self.config.in_channels), image_size, image_size)
        steps = int(num_inference_steps if num_inference_steps is not None else self.config.eval_num_steps)
        if steps <= 0:
            raise ValueError('num_inference_steps must be positive')

        was_training = self._model.training
        self._model.eval()
        try:
            with torch.no_grad(), self._ema_context(bool(use_ema)):
                model_fn = self._model
                if self.diffusion_type == 'ddpm':
                    timesteps = None
                    num_train_timesteps = int(self.config.num_train_timesteps)
                    if steps < num_train_timesteps:
                        values = torch.linspace(num_train_timesteps - 1, 0, steps).round().long().tolist()
                        timesteps = sorted(set(int(v) for v in values), reverse=True)
                    sample = self._ddpm.sample(
                        model_fn,
                        shape,
                        cond_kwargs=cond_kwargs or None,
                        guidance_scale=float(guidance_scale),
                        generator=generator,
                        device=device,
                        dtype=dtype,
                        timesteps=timesteps,
                    )
                else:
                    sample = self._flow.sample(
                        model_fn,
                        shape,
                        num_inference_steps=steps,
                        cond_kwargs=cond_kwargs or None,
                        guidance_scale=float(guidance_scale),
                        generator=generator,
                        device=device,
                        dtype=dtype,
                    )
                if self.mode == 'latent':
                    images = self._decode_latents(sample, image_size)
                else:
                    images = sample.clamp(-1.0, 1.0)
        finally:
            self._model.train(was_training)
        return images
