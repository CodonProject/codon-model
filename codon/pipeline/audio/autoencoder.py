from codon import *

from codon.pipeline.audio.common import AudioPipelineBase, build_audio_autoencoder, config_value_to_plain
from codon.pipeline.audio.config import AudioAutoencoderConfig
from codon.pipeline.base import split_chunk_slices, slice_batch_value

import math


class AudioAutoencoderPipeline(AudioPipelineBase):
    '''Train an audio autoencoder (DAC or CausalAudioVAE) with reconstruction (+ quantization) losses.'''

    def __init__(
        self,
        config: AudioAutoencoderConfig,
        model: Optional[torch.nn.Module] = None,
        callbacks: Optional[List[Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(config, callbacks=callbacks, seed=seed)
        recon_loss = str(getattr(config, 'recon_loss', 'l1')).lower()
        if recon_loss not in ('l1', 'l2', 'mse'):
            raise ValueError(f"recon_loss must be 'l1', 'l2' or 'mse', got {config.recon_loss!r}")
        if recon_loss == 'l2':
            self.recon_loss = 'mse'
        else:
            self.recon_loss = recon_loss
        if model is None:
            params = config_value_to_plain(getattr(config, 'model_kwargs', None) or {})
            if not isinstance(params, dict):
                raise TypeError('model_kwargs must be a mapping')
            if config.sample_rate is not None and 'sample_rate' not in params:
                params['sample_rate'] = int(config.sample_rate)
            model = build_audio_autoencoder(getattr(config, 'autoencoder_type', 'dac'), params)
        self._model = model

    def _recon_loss(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.recon_loss == 'l1':
            return F.l1_loss(reconstruction, target)
        return F.mse_loss(reconstruction, target)

    def _quant_loss(self, output: Any) -> torch.Tensor:
        losses = getattr(output, 'losses', None) or {}
        values = []
        for value in losses.values():
            if torch.is_tensor(value):
                values.append(value.float().mean())
        if not values:
            return torch.zeros((), device=self.device)
        return torch.stack(values).sum()

    def _build_optimizers(self):
        optimizer = self._make_adamw(self._model.named_parameters())
        scheduler = self._make_scheduler(optimizer)
        return {'main': optimizer}, {'main': scheduler}

    def _extra_training_losses(self, output, batch, chunk):
        return {}

    def train_step(self, batch: Any) -> Dict[str, float]:
        audio, _ = self._batch_inputs(batch)
        batch_size = audio.shape[0]
        if batch_size == 0:
            raise ValueError('empty batch')
        self._model.train()
        optimizer = self._optimizers['main']
        optimizer.zero_grad(set_to_none=True)
        accum = max(1, int(getattr(self.config, 'grad_accum_steps', 1) or 1))
        slices = split_chunk_slices(batch_size, accum)
        metrics = {'loss/train': 0.0, 'loss/recon': 0.0, 'loss/quant': 0.0}
        recon_weight = float(getattr(self.config, 'recon_weight', 1.0))
        quant_weight = float(getattr(self.config, 'quant_weight', 1.0))

        for chunk in slices:
            chunk_audio = slice_batch_value(audio, chunk, batch_size)
            weight = float(chunk.stop - chunk.start) / float(batch_size)
            output = self._model(chunk_audio, sample_rate=self.config.sample_rate)
            recon = self._recon_loss(output.reconstruction, chunk_audio)
            quant = self._quant_loss(output)
            total = recon_weight * recon + quant_weight * quant
            for name, extra in self._extra_training_losses(output, batch, chunk).items():
                total = total + extra
                metrics[name] = metrics.get(name, 0.0) + float(extra.detach().item()) * weight
            (total * weight).backward()
            metrics['loss/train'] += float(total.detach().item()) * weight
            metrics['loss/recon'] += float(recon.detach().item()) * weight
            metrics['loss/quant'] += float(quant.detach().item()) * weight

        self._clip_gradients(self._model.parameters())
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
        total_loss = 0.0
        total_snr = 0.0
        total = 0
        use_ema = bool(getattr(self.config, 'eval_use_ema', True))
        with torch.no_grad(), self._ema_context(use_ema):
            for batch in self._iter_batches(dataset, shuffle=False):
                audio, _ = self._batch_inputs(batch)
                output = self._model(audio, sample_rate=self.config.sample_rate)
                recon = self._recon_loss(output.reconstruction, audio)
                quant = self._quant_loss(output)
                loss = float(getattr(self.config, 'recon_weight', 1.0)) * recon + float(
                    getattr(self.config, 'quant_weight', 1.0)
                ) * quant
                signal = audio.pow(2).mean()
                noise = (output.reconstruction - audio).pow(2).mean()
                snr = 10.0 * torch.log10((signal / (noise + 1e-8)).clamp(min=1e-8))
                count = int(audio.shape[0])
                total_loss += float(loss.detach().item()) * count
                total_snr += float(snr.detach().item()) * count
                total += count
        self._model.train(was_training)
        return {'loss/eval': total_loss / max(1, total), 'snr/eval': total_snr / max(1, total)}

    @torch.no_grad()
    def reconstruct(self, audio: torch.Tensor) -> torch.Tensor:
        '''Reconstruct a waveform batch [B, 1, T].'''
        if not self._setup_done:
            self.setup()
        was_training = self._model.training
        self._model.eval()
        audio = audio.to(self.device)
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        try:
            output = self._model(audio, sample_rate=self.config.sample_rate)
            return output.reconstruction
        finally:
            self._model.train(was_training)
