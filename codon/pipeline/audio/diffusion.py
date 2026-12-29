from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from codon.impl import DiT
from codon.impl.whisper_tiny import WhisperTinyAudioEncoder
from codon.loss.repa import REPALoss
from codon.pipeline.audio.common import (
    AudioPipelineBase,
    build_audio_autoencoder,
    config_value_to_plain,
)
from codon.pipeline.audio.config import AudioDiffusionConfig
from codon.pipeline.base import split_chunk_slices
from codon.sampler import DDPMSampler, FlowMatchingSampler, classifier_free_guidance
from codon.sampler.base import randn_tensor

import math


class AudioDiffusionPipeline(AudioPipelineBase):
    '''Audio diffusion training pipeline: DiT on waveform or DAC latents, DDPM/flow, CFG, optional REPA.'''

    _WHISPER_SAMPLE_RATE = 16000

    def __init__(
        self,
        config: AudioDiffusionConfig,
        model: Optional[torch.nn.Module] = None,
        autoencoder: Optional[torch.nn.Module] = None,
        callbacks: Optional[List[Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(config, callbacks=callbacks, seed=seed)
        self.mode = str(getattr(config, 'mode', 'latent')).lower()
        if self.mode not in ('latent', 'waveform'):
            raise ValueError(f"mode must be 'latent' or 'waveform', got {config.mode!r}")
        self.diffusion_type = str(getattr(config, 'diffusion_type', 'ddpm')).lower()
        if self.diffusion_type not in ('ddpm', 'flow'):
            raise ValueError(f"diffusion_type must be 'ddpm' or 'flow', got {config.diffusion_type!r}")
        if float(getattr(config, 'sample_rate', 0) or 0) <= 0:
            raise ValueError('sample_rate must be positive')
        if float(getattr(config, 'duration', 0) or 0) <= 0:
            raise ValueError('duration must be positive')
        for name in ('class_dropout_prob',):
            value = getattr(config, name, 0.0)
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f'{name} must be in [0, 1], got {value}')

        # Autoencoder (latent mode).
        self._autoencoder: Optional[torch.nn.Module] = autoencoder
        self._latent_channels = 1
        self._latent_hop = 1
        self._latent_scaling = 1.0
        if self.mode == 'latent':
            if self._autoencoder is None:
                params = config_value_to_plain(getattr(config, 'autoencoder_kwargs', None) or {})
                if not isinstance(params, dict):
                    raise TypeError('autoencoder_kwargs must be a mapping')
                if config.sample_rate is not None and 'sample_rate' not in params:
                    params['sample_rate'] = int(config.sample_rate)
                self._autoencoder = build_audio_autoencoder(
                    getattr(config, 'autoencoder_type', 'dac'), params
                )
            self._autoencoder.eval()
            for parameter in self._autoencoder.parameters():
                parameter.requires_grad_(False)
            self._latent_channels = int(getattr(self._autoencoder, 'latent_channels', 0) or 0)
            if self._latent_channels <= 0:
                raise ValueError('latent autoencoder must expose latent_channels')
            self._latent_hop = int(getattr(self._autoencoder, 'hop_length', 0) or 0)
            if self._latent_hop <= 0:
                raise ValueError('latent autoencoder must expose hop_length')
            scaling = getattr(config, 'latent_scaling_factor', None)
            if scaling is None:
                scaling = getattr(self._autoencoder, 'scaling_factor', 1.0)
            self._latent_scaling = float(scaling if scaling else 1.0)
        elif autoencoder is not None:
            raise ValueError('autoencoder is only supported in latent mode')

        # Diffusion schedule / samplers.
        schedule_kwargs = dict(
            num_train_timesteps=int(getattr(config, 'num_train_timesteps', 1000)),
            beta_schedule=str(getattr(config, 'beta_schedule', 'linear')),
            beta_start=float(getattr(config, 'beta_start', 1e-4)),
            beta_end=float(getattr(config, 'beta_end', 0.02)),
        )
        self._ddpm = DDPMSampler(**schedule_kwargs)
        self._flow = FlowMatchingSampler()

        # Model.
        if model is None:
            params = config_value_to_plain(getattr(config, 'dit_kwargs', None) or {})
            if not isinstance(params, dict):
                raise TypeError('dit_kwargs must be a mapping')
            params.setdefault('input_dim', 1)
            params.setdefault('in_channels', self._latent_channels if self.mode == 'latent' else 1)
            expected_channels = self._latent_channels if self.mode == 'latent' else 1
            if int(params['in_channels']) != expected_channels:
                raise ValueError(
                    f'dit_kwargs in_channels={params["in_channels"]} does not match expected {expected_channels} '
                    f'for mode={self.mode!r}'
                )
            params.setdefault('out_channels', int(params['in_channels']))
            params.setdefault('patch_size', int(getattr(config, 'patch_size', 2)))
            params.setdefault('num_classes', getattr(config, 'num_classes', None))
            params.setdefault('class_dropout_prob', float(getattr(config, 'class_dropout_prob', 0.0)))
            if getattr(config, 'time_scale', None) is not None:
                params.setdefault('time_scale', float(config.time_scale))
            elif self.diffusion_type == 'flow':
                params.setdefault('time_scale', 1000.0)
            else:
                params.setdefault('time_scale', 1.0)
            model = DiT(**params)
        self._model = model
        self._dit_patch_size = int(getattr(model, 'patch_size', 1) or 1)

        # Optional REPA alignment to a frozen audio encoder.
        self._repa_weight = float(getattr(config, 'repa_weight', 0.0) or 0.0)
        if self._repa_weight < 0:
            raise ValueError('repa_weight must be non-negative')
        self._repa_loss: Optional[REPALoss] = None
        self._repa_encoder: Optional[torch.nn.Module] = None
        self._repa_depth = int(getattr(config, 'repa_depth', 4) or 4)
        if self._repa_weight > 0:
            depth = int(getattr(model, 'depth', 0) or 0)
            if depth <= 0 or not 1 <= self._repa_depth <= depth:
                raise ValueError(f'repa_depth must be in [1, {depth}], got {self._repa_depth}')
            encoder_name = str(getattr(config, 'repa_encoder', 'whisper_tiny')).lower()
            if encoder_name not in ('whisper_tiny', 'whisper', 'whisper-tiny'):
                raise ValueError(f'unsupported repa encoder: {config.repa_encoder!r}')
            enc_params = config_value_to_plain(getattr(config, 'repa_encoder_kwargs', None) or {})
            if not isinstance(enc_params, dict):
                raise TypeError('repa_encoder_kwargs must be a mapping')
            enc_params.setdefault('num_mel_bins', int(getattr(config, 'repa_num_mel_bins', 80)))
            self._repa_encoder = WhisperTinyAudioEncoder(**enc_params)
            if bool(getattr(config, 'repa_pretrained', False)):
                self._repa_encoder.from_remote()
            self._repa_encoder.eval()
            for parameter in self._repa_encoder.parameters():
                parameter.requires_grad_(False)
            hidden_size = getattr(model, 'hidden_size', None)
            if hidden_size is None:
                raise ValueError('model must expose hidden_size for REPA')
            z_dim = int(getattr(self._repa_encoder, 'model_dim', 0) or 0)
            if z_dim <= 0:
                raise ValueError('REPA encoder must expose model_dim')
            self._repa_loss = REPALoss(
                hidden_size=int(hidden_size),
                z_dim=z_dim,
                projector_dim=int(getattr(config, 'repa_projector_dim', 2048)),
            )
            self._repa_mel = None
            self._repa_n_fft = int(getattr(config, 'repa_n_fft', 400))
            self._repa_hop = int(getattr(config, 'repa_hop_length', 160))
            self._repa_num_mel_bins = int(getattr(config, 'repa_num_mel_bins', 80))

    # ------------------------------------------------------------------ helpers
    @property
    def autoencoder(self) -> Optional[torch.nn.Module]:
        return self._autoencoder

    def _prepare_setup(self) -> None:
        if self._autoencoder is not None:
            self._autoencoder = self._autoencoder.to(self.device)
            self._autoencoder.eval()
        if self._repa_encoder is not None:
            self._repa_encoder = self._repa_encoder.to(self.device)
            self._repa_encoder.eval()
        if self._repa_loss is not None:
            self._repa_loss = self._repa_loss.to(self.device)

    def _build_optimizers(self):
        named_params = list(self._model.named_parameters())
        if self._repa_loss is not None:
            named_params += [(f'repa_loss.{name}', parameter) for name, parameter in self._repa_loss.named_parameters()]
        optimizer = self._make_adamw(named_params)
        scheduler = self._make_scheduler(optimizer)
        return {'main': optimizer}, {'main': scheduler}

    def _latent_frames(self, waveform_length: int) -> int:
        return max(1, int(math.ceil(waveform_length / max(1, self._latent_hop))))

    def _encode_waveforms(self, waveforms: torch.Tensor) -> torch.Tensor:
        if self._autoencoder is None:
            raise RuntimeError('latent autoencoder is not initialized')
        with torch.no_grad():
            latent = self._autoencoder.encode_latent(waveforms, sample_rate=self.config.sample_rate)
        return latent * self._latent_scaling

    def _decode_latents(self, latents: torch.Tensor, waveform_length: int) -> torch.Tensor:
        if self._autoencoder is None:
            raise RuntimeError('latent autoencoder is not initialized')
        decoded = self._autoencoder.decode_latent(latents / self._latent_scaling)
        if decoded.shape[-1] < waveform_length:
            decoded = F.pad(decoded, (0, waveform_length - decoded.shape[-1]))
        return decoded[..., :waveform_length].clamp(-1.0, 1.0)

    def _prepare_training_input(self, waveforms: torch.Tensor) -> torch.Tensor:
        if self.mode == 'latent':
            return self._encode_waveforms(waveforms)
        return waveforms

    def _condition_kwargs(self, labels: Optional[torch.Tensor]) -> Dict[str, Any]:
        if labels is None:
            return {}
        num_classes = getattr(self._model, 'num_classes', None)
        if num_classes is None:
            num_classes = getattr(self.config, 'num_classes', None)
        if int(num_classes or 0) <= 0:
            return {}
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=self.device)
        return {'y': labels.to(device=self.device).long()}

    def _hidden_grid(self, model_input: torch.Tensor) -> Tuple[int]:
        length = int(model_input.shape[-1])
        return (max(1, int(math.ceil(length / max(1, self._dit_patch_size)))),)

    def _get_repa_mel_transform(self):
        if self._repa_mel is None:
            try:
                import torchaudio
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError('audio REPA requires torchaudio') from exc
            self._repa_mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=self._WHISPER_SAMPLE_RATE,
                n_fft=self._repa_n_fft,
                hop_length=self._repa_hop,
                n_mels=self._repa_num_mel_bins,
                power=2.0,
                mel_scale='slaney',
                norm='slaney',
            ).to(self.device)
        return self._repa_mel

    def _repa_target(self, waveforms: torch.Tensor, hidden_grid: Tuple[int]) -> torch.Tensor:
        if self._repa_encoder is None:
            raise RuntimeError('REPA encoder is not initialized')
        try:
            import torchaudio
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError('audio REPA requires torchaudio') from exc
        mono = waveforms.mean(dim=1)
        if int(self.config.sample_rate) != self._WHISPER_SAMPLE_RATE:
            mono = torchaudio.functional.resample(
                mono, int(self.config.sample_rate), self._WHISPER_SAMPLE_RATE
            )
        with torch.no_grad():
            mel = self._get_repa_mel_transform()(mono)
            mel = torch.log10(mel.clamp(min=1e-10))
            if mel.shape[-1] > 3000:
                mel = mel[..., :3000]
            features = self._repa_encoder(mel)[0]  # [B, L_enc, C]
            num_tokens = int(hidden_grid[0])
            if features.shape[1] != num_tokens:
                tokens = features.transpose(1, 2).float()
                if num_tokens == 1:
                    tokens = tokens.mean(dim=-1, keepdim=True)
                elif tokens.shape[-1] == 1:
                    tokens = tokens.expand(-1, -1, num_tokens)
                else:
                    tokens = F.interpolate(
                        tokens,
                        size=(num_tokens,),
                        mode='linear',
                        align_corners=False,
                    )
                features = tokens.transpose(1, 2).to(features.dtype)
        return features.detach()

    def _training_loss(
        self,
        waveforms: torch.Tensor,
        labels: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = waveforms.shape[0]
        model_input = self._prepare_training_input(waveforms)
        noise = randn_tensor(model_input.shape, device=self.device, dtype=model_input.dtype)
        cond_kwargs = self._condition_kwargs(labels)
        use_repa = self._repa_loss is not None
        if self.diffusion_type == 'ddpm':
            timesteps = torch.randint(
                0,
                int(getattr(self.config, 'num_train_timesteps', 1000)),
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

        if use_repa:
            prediction, hidden = self._model(
                x_t,
                model_t,
                hidden_layer_indices=self._repa_depth,
                **cond_kwargs,
            )
            hidden_grid = self._hidden_grid(model_input)
            repa_target = self._repa_target(waveforms, hidden_grid)
            repa_value = self._repa_loss(hidden, repa_target).loss
        else:
            prediction = self._model(x_t, model_t, **cond_kwargs)
            repa_value = model_input.new_zeros(())

        return F.mse_loss(prediction, target), repa_value

    # ------------------------------------------------------------------ training
    def train_step(self, batch: Any) -> Dict[str, float]:
        waveforms, labels = self._batch_inputs(batch)
        batch_size = int(waveforms.shape[0])
        if batch_size == 0:
            raise ValueError('empty batch')
        self._model.train()
        optimizer = self._optimizers['main']
        optimizer.zero_grad(set_to_none=True)
        accum = max(1, int(getattr(self.config, 'grad_accum_steps', 1) or 1))
        slices = split_chunk_slices(batch_size, accum)
        metrics = {'loss/train': 0.0, 'loss/diffusion': 0.0, 'loss/repa': 0.0}

        for chunk in slices:
            chunk_waveforms = waveforms[chunk]
            chunk_labels = labels[chunk] if labels is not None else None
            weight = float(chunk.stop - chunk.start) / float(batch_size)
            diffusion_loss, repa_loss = self._training_loss(chunk_waveforms, chunk_labels)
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
                waveforms, labels = self._batch_inputs(batch)
                diffusion_loss, repa_loss = self._training_loss(waveforms, labels)
                loss = diffusion_loss + self._repa_weight * repa_loss
                count = int(waveforms.shape[0])
                total_loss += float(loss.detach().item()) * count
                total += count
        self._model.train(was_training)
        return {'loss/eval': total_loss / max(1, total)}

    # ------------------------------------------------------------------ sampling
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
        '''Generate audio waveforms in [-1, 1] with shape [num_samples, 1, sample_length].'''
        if num_samples <= 0:
            raise ValueError('num_samples must be positive')
        if not self._setup_done:
            self.setup()
        if device is None:
            device = self.device
        if dtype is None:
            dtype = next(self._model.parameters()).dtype
        sample_rate = int(getattr(self.config, 'sample_rate', 0) or 0)
        duration = float(getattr(self.config, 'duration', 0) or 0)
        waveform_length = max(1, int(round(sample_rate * duration)))
        if labels is not None:
            labels = torch.as_tensor(labels, device=device).long()
            if labels.ndim == 0:
                labels = labels.expand(num_samples)
            if labels.numel() != num_samples:
                raise ValueError(f'Expected {num_samples} labels, got {labels.numel()}')
            cond_kwargs: Dict[str, Any] = {'y': labels}
            if guidance_scale is None:
                guidance_scale = float(getattr(self.config, 'eval_guidance_scale', 1.0))
        else:
            cond_kwargs = {}
            guidance_scale = 1.0
        if guidance_scale is None:
            guidance_scale = 1.0

        if self.mode == 'latent':
            shape = (num_samples, self._latent_channels, self._latent_frames(waveform_length))
        else:
            shape = (num_samples, 1, waveform_length)
        steps = int(
            num_inference_steps
            if num_inference_steps is not None
            else getattr(self.config, 'eval_num_steps', 50)
        )
        if steps <= 0:
            raise ValueError('num_inference_steps must be positive')

        was_training = self._model.training
        self._model.eval()
        try:
            with torch.no_grad(), self._ema_context(bool(use_ema)):
                model_fn = self._model
                if self.diffusion_type == 'ddpm':
                    timesteps = None
                    num_train_timesteps = int(getattr(self.config, 'num_train_timesteps', 1000))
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
                    waveforms = self._decode_latents(sample, waveform_length)
                else:
                    waveforms = sample.clamp(-1.0, 1.0)
        finally:
            self._model.train(was_training)
        return waveforms
