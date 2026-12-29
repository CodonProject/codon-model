from typing import Optional
import torch
from codon.base import BasicModel

from codon.impl.whisper_tiny import WhisperTinyAudioEncoder
from codon.block.mlp import MLP

from .config import MotifChordConfig


class MotifChordAudioProjector(BasicModel):

    def __init__(self, config: MotifChordConfig):
        super().__init__()

        self.encoder = WhisperTinyAudioEncoder(
            pool_stride=config.audio_pool_stride,
        ).from_remote().freeze()
        self._encoder_dtype = next(self.encoder.parameters()).dtype

        self.proj = MLP(
            in_features=config.audio_dim,
            hidden_features=config.model_dim,
            out_features=config.model_dim,
            bias=False,
            dropout=config.dropout,
        )

    @torch.compiler.disable
    def forward(
        self,
        mel: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # The frozen tower (+ projection) runs eagerly as a whole: with torch.compile the heavy tower stays outside the graph,
        # the same approach as VisionEmbedding.embed_image in codon/motif/base.py.
        # The frozen tower runs under no_grad and is not protected by autocast: the input must match the tower dtype first,
        # otherwise half-precision training raises errors such as Input type (float) and weight type (bf16).
        with torch.no_grad():
            feats, _ = self.encoder(
                mel.to(self._encoder_dtype), attention_mask=attention_mask
            )
        return self.proj(feats.to(next(self.proj.parameters()).dtype))