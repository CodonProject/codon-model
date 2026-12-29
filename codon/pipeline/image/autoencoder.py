from typing import Any, Dict, List, Optional
import torch
import torch.nn.functional as F
import math

from codon.impl import PatchDiscriminator
from codon.loss.image import ImageCombinedLoss
from codon.pipeline.image.common import (
    ImagePipelineBase,
    build_autoencoder_model,
    get_batch_images_labels,
)
from codon.pipeline.image.config import ImageAutoencoderConfig


class ImageAutoencoderPipeline(ImagePipelineBase):
    '''Image autoencoder training pipeline (reconstruction + quantization + adversarial + perceptual).'''

    def __init__(
        self,
        config: ImageAutoencoderConfig,
        model: Optional[torch.nn.Module] = None,
        discriminator: Optional[torch.nn.Module] = None,
        callbacks: Optional[List[Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(config, callbacks=callbacks, seed=seed)
        if config.recon_loss.lower() not in ('l1', 'l2', 'mse'):
            raise ValueError(f"recon_loss must be 'l1', 'l2' or 'mse', got {config.recon_loss!r}")
        if config.value_range not in ('01', '-11'):
            raise ValueError(f"value_range must be '01' or '-11', got {config.value_range!r}")
        self._model = model if model is not None else build_autoencoder_model(config.autoencoder_type, config.model_kwargs)
        self._disc: Optional[torch.nn.Module] = discriminator
        if self._disc is None and float(config.adv_weight) > 0:
            in_channels = int(getattr(self._model, 'in_channels', 3) or 3)
            self._disc = PatchDiscriminator(
                in_channels=in_channels,
                hidden_dim=int(config.disc_hidden_dim),
                num_layers=int(config.disc_num_layers),
            )
        self._perceptual: Optional[ImageCombinedLoss] = None

    def _prepare_setup(self) -> None:
        if self._disc is not None:
            self._disc = self._disc.to(self.device)
        if self._perceptual is None and float(self.config.perceptual_weight) > 0:
            if not (self.config.perceptual_vgg or self.config.perceptual_alex or self.config.perceptual_lpips):
                weight_vgg = 1.0
            else:
                weight_vgg = 1.0 if self.config.perceptual_vgg else None
            weight_alex = 1.0 if self.config.perceptual_alex else None
            weight_lpips = 1.0 if self.config.perceptual_lpips else None
            self._perceptual = ImageCombinedLoss(
                weight_vgg=weight_vgg,
                weight_alex=weight_alex,
                weight_lpips=weight_lpips,
                input_range=self.config.value_range,
                device=self.device,
            ).eval()
            for parameter in self._perceptual.parameters():
                parameter.requires_grad_(False)
        if self._perceptual is not None:
            self._perceptual = self._perceptual.to(self.device).eval()

    def _build_optimizers(self):
        optimizer_g = self._make_adamw(self._model.named_parameters())
        optimizers: Dict[str, torch.optim.Optimizer] = {'generator': optimizer_g}
        schedulers: Dict[str, Optional[torch.optim.lr_scheduler.LRScheduler]] = {}
        scheduler_g = self._make_scheduler(optimizer_g)
        if scheduler_g is not None:
            schedulers['generator'] = scheduler_g
        if self._disc is not None:
            optimizer_d = self._make_adamw(self._disc.named_parameters())
            optimizers['discriminator'] = optimizer_d
            scheduler_d = self._make_scheduler(optimizer_d)
            if scheduler_d is not None:
                schedulers['discriminator'] = scheduler_d
        return optimizers, schedulers

    @staticmethod
    def _quantization_loss(output: Any, reference: torch.Tensor) -> torch.Tensor:
        total = reference.new_zeros(())
        losses = getattr(output, 'losses', None) or {}
        for value in losses.values():
            if torch.is_tensor(value):
                total = total + value.to(device=reference.device, dtype=reference.dtype)
        return total

    def _reconstruction_loss(self, reconstruction: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        name = self.config.recon_loss.lower()
        if name == 'l1':
            return F.l1_loss(reconstruction, images)
        return F.mse_loss(reconstruction, images)

    def train_step(self, batch: Any) -> Dict[str, float]:
        images, _ = get_batch_images_labels(batch)
        images = images.to(self.device, non_blocking=True)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        batch_size = images.shape[0]
        if batch_size == 0:
            raise ValueError('empty batch')
        accum = max(1, int(getattr(self.config, 'grad_accum_steps', 1) or 1))
        chunk = max(1, (batch_size + accum - 1) // accum)
        config = self.config

        self._model.train()
        if self._disc is not None:
            self._disc.train()

        disc_metrics = {'loss/disc': 0.0, 'loss/disc_real': 0.0, 'loss/disc_fake': 0.0}
        if self._disc is not None:
            optimizer_d = self._optimizers['discriminator']
            optimizer_d.zero_grad(set_to_none=True)
            for start in range(0, batch_size, chunk):
                end = min(batch_size, start + chunk)
                real_images = images[start:end]
                weight = float(end - start) / float(batch_size)
                with torch.no_grad():
                    output = self.model(real_images)
                    fake_images = output.reconstruction.detach()
                real_logits = self._disc(real_images)
                fake_logits = self._disc(fake_images)
                loss_real = F.mse_loss(real_logits, torch.ones_like(real_logits))
                loss_fake = F.mse_loss(fake_logits, torch.zeros_like(fake_logits))
                loss_d = 0.5 * (loss_real + loss_fake)
                (loss_d * weight).backward()
                disc_metrics['loss/disc'] += float(loss_d.detach().item()) * weight
                disc_metrics['loss/disc_real'] += float(loss_real.detach().item()) * weight
                disc_metrics['loss/disc_fake'] += float(loss_fake.detach().item()) * weight
            self._clip_gradients(self._disc.parameters())
            optimizer_d.step()

        optimizer_g = self._optimizers['generator']
        optimizer_g.zero_grad(set_to_none=True)
        totals = {
            'loss/train': 0.0,
            'loss/recon': 0.0,
            'loss/quant': 0.0,
            'loss/perceptual': 0.0,
            'loss/adv': 0.0,
        }
        for start in range(0, batch_size, chunk):
            end = min(batch_size, start + chunk)
            real_images = images[start:end]
            weight = float(end - start) / float(batch_size)
            output = self.model(real_images)
            reconstruction = output.reconstruction
            recon_loss = self._reconstruction_loss(reconstruction, real_images)
            quant_loss = self._quantization_loss(output, reconstruction)
            perceptual_loss = reconstruction.new_zeros(())
            if self._perceptual is not None:
                perceptual_loss = self._perceptual(reconstruction, real_images).loss
            adversarial_loss = reconstruction.new_zeros(())
            if self._disc is not None:
                fake_logits = self._disc(reconstruction)
                adversarial_loss = F.mse_loss(fake_logits, torch.ones_like(fake_logits))
            total = (
                float(config.recon_weight) * recon_loss
                + float(config.quant_weight) * quant_loss
                + float(config.perceptual_weight) * perceptual_loss
                + float(config.adv_weight) * adversarial_loss
            )
            (total * weight).backward()
            totals['loss/train'] += float(total.detach().item()) * weight
            totals['loss/recon'] += float(recon_loss.detach().item()) * weight
            totals['loss/quant'] += float(quant_loss.detach().item()) * weight
            totals['loss/perceptual'] += float(perceptual_loss.detach().item()) * weight
            totals['loss/adv'] += float(adversarial_loss.detach().item()) * weight

        self._clip_gradients(self._model.parameters())
        optimizer_g.step()
        self._step_schedulers()
        self._update_ema()

        metrics: Dict[str, float] = dict(totals)
        metrics.update(disc_metrics)
        metrics['lr'] = self.current_lr
        return metrics

    def evaluate(self, dataset: Optional[Any] = None) -> Dict[str, float]:
        if dataset is None:
            return {}
        self._model.eval()
        if self._disc is not None:
            self._disc.eval()
        recon_total = 0.0
        psnr_total = 0.0
        total = 0
        use_ema = bool(getattr(self.config, 'eval_use_ema', True))
        max_value = 1.0 if self.config.value_range == '01' else 2.0
        with self._ema_context(use_ema), torch.no_grad():
            for batch in self._iter_batches(dataset, shuffle=False):
                images, _ = get_batch_images_labels(batch)
                images = images.to(self.device, non_blocking=True)
                if images.ndim == 3:
                    images = images.unsqueeze(0)
                output = self.model(images)
                reconstruction = output.reconstruction
                recon_loss = self._reconstruction_loss(reconstruction, images)
                count = int(images.shape[0])
                weighted = count / max(1, total + count)
                recon_total += float(recon_loss.detach().item()) * count
                mse = float(F.mse_loss(reconstruction, images).detach().item())
                psnr = 10.0 * math.log10((max_value * max_value) / max(mse, 1e-12))
                psnr_total += psnr * count
                total += count
                del weighted
        self._model.train()
        return {
            'loss/eval': recon_total / max(1, total),
            'psnr/eval': psnr_total / max(1, total),
        }

    def _extra_state_payload(self) -> Dict[str, Any]:
        if self._disc is not None:
            return {'discriminator': self._disc.state_dict()}
        return {}

    def _load_extra_payload(self, payload: Dict[str, Any]) -> None:
        if self._disc is not None and 'discriminator' in payload:
            self._disc.load_state_dict(payload['discriminator'])
