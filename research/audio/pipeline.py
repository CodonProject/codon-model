"""Codec adaptation and multi-loss pipeline."""

from __future__ import annotations

from typing import Optional

import torch

from codon.pipeline.audio import (
    AudioAutoencoderPipeline,
)
from research.losses import (
    stage_scale,
)
from research.model import CausalAudioVAE, CausalAudioVAEOutput
from research.repa import training_losses


class PipelineCausalAudioVAE(CausalAudioVAE):
    """Research CausalAudioVAE whose forward pass satisfies the pipeline API.

    ``research.model.CausalAudioVAE`` returns tensors; the audio autoencoder
    pipeline calls ``model(audio, sample_rate=...)`` and reads
    ``output.reconstruction`` / ``output.losses``.  Only ``forward`` differs
    here: the input is validated and padded through
    ``AudioAutoencoder.preprocess``, the latent is encoded/decoded with the
    research model's own methods, and the result is wrapped in
    :class:`research.model.CausalAudioVAEOutput`.
    """

    def forward(
        self,
        x: torch.Tensor,
        sample_rate: Optional[int] = None,
    ) -> CausalAudioVAEOutput:
        original_length = x.shape[-1]
        padded = self.preprocess(x, sample_rate)
        latent = self.encode(padded)
        reconstruction = self.decode(latent, target_length=original_length)
        return CausalAudioVAEOutput(
            reconstruction=reconstruction,
            latent=latent,
            aux={"length": original_length, "frames": latent.shape[-1]},
        )


class ResearchAudioAutoencoderPipeline(AudioAutoencoderPipeline):
    """AudioAutoencoderPipeline that scores the causal model's one-hop delay.

    The encoder emits latent frame ``j`` at input position ``j * hop_length``
    and decoder output block ``j`` only sees latent frames ``<= j``.  Output
    block ``j`` therefore reconstructs input block ``j - 1``: the model output
    lags the target by one hop.  This pipeline compares the aligned segments
    ``reconstruction[..., hop:]`` and ``target[..., :-hop]`` in the loss and
    in ``snr/eval``.
    """

    teacher = None

    training_args = None

    def _extra_state_payload(self):
        extra = super()._extra_state_payload()
        if hasattr(self._model, "codec_config"):
            extra["codec_config"] = self._model.codec_config
            extra["torch_rng"] = torch.get_rng_state()
            if self.device.type == "cuda":
                extra["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        if self.training_args is not None:
            extra["research_args"] = vars(self.training_args).copy()
        if self.teacher is not None:
            extra["repa_state"] = self.teacher.state_dict()
        return extra

    def _load_extra_payload(self, payload):
        super()._load_extra_payload(payload)
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"].cpu())
            if self.device.type == "cuda" and "cuda_rng" in payload:
                torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), self.device)
        elif self.training_args is not None and self.state.global_step:
            # Old runs have no RNG state. Avoid replaying the first shuffle on every resume.
            torch.manual_seed(self.training_args.seed + self.state.global_step)
        if self.teacher is not None and "repa_state" in payload:
            self.teacher.load_state_dict(payload["repa_state"])

    def setup(self):
        was_ready = self._setup_done
        super().setup()
        if not was_ready and self._ema is not None:
            self._ema._capture = self.state.global_step

    def train_step(self, batch):
        if self.training_args is not None:
            scale = stage_scale(self.training_args, self.state.global_step)
            self._model.latent_noise = scale * self.training_args.latent_noise
        return super().train_step(batch)

    def _extra_training_losses(self, output, batch, chunk):
        if self.training_args is None:
            return {}
        scale = stage_scale(self.training_args, self.state.global_step)
        texts = batch["text"][chunk] if self.teacher else None
        return training_losses(
            self._model, self.teacher, output.latent, texts, self.training_args, scale
        )
