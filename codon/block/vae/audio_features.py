"""Reusable causal waveform alignment and synthesis layers."""
import torch
from codon.block.conv.causal import CausalConv, CausalConvState
from codon.ops.audio import try_pack, try_short_conv


def align_reconstruction(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    hop_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align a one-hop-delayed causal reconstruction with its target.

    Encoder latent frame ``j`` ends at input sample ``j * hop_length`` and
    decoder output block ``j`` only depends on latent frames ``<= j``, so
    output block ``j`` reconstructs input block ``j - 1``: the waveform lags
    the input by one hop.  Training losses and SNR must therefore compare
    ``reconstruction[..., hop:]`` against ``target[..., :-hop]`` instead of
    comparing the tensors sample-for-sample at the same index.

    Returns the aligned ``(reconstruction, target)`` pair.  Clips no longer
    than one hop are returned unchanged; mismatched lengths raise ValueError.
    """
    if reconstruction.shape[-1] != target.shape[-1]:
        raise ValueError(
            f"reconstruction length {reconstruction.shape[-1]} does not match "
            f"target length {target.shape[-1]}"
        )
    shift = int(hop_length)
    if shift <= 0 or target.shape[-1] <= shift:
        return reconstruction, target
    return reconstruction[..., shift:], target[..., :-shift]


class AudioCausalConv(CausalConv):
    """Use fast staging only for the plain Conv1d layers in the waveform codec."""

    def _packed(self, x, state, scale):
        if (not x.is_cuda or x.ndim != 3 or x.size(1) != self.block.conv.in_channels
                or self.dim != 1 or self.use_res or self.stride != 1
                or self.weight_norm or self.padding < 1 or self.block.norm is not None
                or self.block.act is not None or self.block.dropout is not None
                or (state is not None and (not isinstance(state, CausalConvState)
                    or state.total < 0 or state.batch_size not in (None, x.size(0))))):
            return None
        history = None if state is None else state.history
        full = try_pack(x, history, self.padding, scale)
        if full is None:
            return None
        out = try_short_conv(full, self.block.conv) if state is not None else None
        if out is None:
            out = self.block(full)
        if state is not None:
            state.history = full[..., -self.padding:].detach()
            state.total += x.size(-1) * scale
        return out

    def forward(self, x, state=None):
        if state is not None:
            out = self._packed(x, state, 1)
            if out is not None:
                return out
        return super().forward(x, state=state)


class NearestCausalUpsample(AudioCausalConv):
    """Zero-order hold followed by a streaming left-padded convolution."""

    def __init__(self, block):
        scale = block.stride
        super().__init__(block.in_channels, block.out_channels, kernel_size=2 * scale,
                         use_res=False, activation=None, dropout=0.0, weight_norm=False)
        self.scale = scale

    def forward(self, x, state=None):
        out = self._packed(x, state, self.scale)
        if out is not None:
            return out
        return CausalConv.forward(self, x.repeat_interleave(self.scale, dim=-1), state=state)
