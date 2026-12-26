"""Verify the exact 42,000,000-parameter budget and a tiny forward pass."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from codon import BasicModel  # noqa: E402
from codon.block.attention.mha import MultiHeadAttention  # noqa: E402
from codon.block.conv import (  # noqa: E402
    CausalConv,
    CausalConvTranspose,
)
from codon.block.conv.block import ConvBlock  # noqa: E402
from codon.block.mlp import MLP  # noqa: E402
from codon.block.norm import LayerNorm  # noqa: E402
from research.model import CausalAudioVAE, count_parameters  # noqa: E402
from research.params import (  # noqa: E402
    DECODER_TARGET,
    DEFAULT_DECODER_CONFIG,
    DEFAULT_ENCODER_CONFIG,
    ENCODER_TARGET,
    TOTAL_TARGET,
    decoder_param_count,
    encoder_param_count,
)


def main() -> None:
    model = CausalAudioVAE()
    counts = model.parameter_counts()
    analytic_enc = encoder_param_count(**DEFAULT_ENCODER_CONFIG)
    analytic_dec = decoder_param_count(**DEFAULT_DECODER_CONFIG)

    print(f"encoder: {counts['encoder']:,} (analytic {analytic_enc:,})")
    print(f"decoder: {counts['decoder']:,} (analytic {analytic_dec:,})")
    print(f"total:   {counts['total']:,}")
    print(f"hop_length={model.hop_length}, latent_dim={model.latent_dim}")

    assert counts["encoder"] == analytic_enc == ENCODER_TARGET
    assert counts["decoder"] == analytic_dec == DECODER_TARGET
    assert counts["total"] == TOTAL_TARGET == 42_000_000
    assert isinstance(model, BasicModel)
    assert isinstance(model.encoder.stem[0].conv, CausalConv)
    assert isinstance(model.encoder.stem[0].conv.block, ConvBlock)
    assert isinstance(model.encoder.blocks[0].attn.attn, MultiHeadAttention)
    assert isinstance(model.encoder.blocks[0].ffn.mlp, MLP)
    assert isinstance(model.encoder.final_norm, LayerNorm)
    assert isinstance(model.decoder.up_blocks[0].up, CausalConvTranspose)
    assert isinstance(model.decoder.up_blocks[0].norm.norm, LayerNorm)
    assert model.encoder.blocks[0].attn.attn.window_size == 63
    print(
        "codon components: CausalConv, CausalConvTranspose, ConvBlock, "
        "LayerNorm, MultiHeadAttention, MLP.SwiGLU, BasicModel"
    )

    # Shape / causality smoke check: a multiple-of-320 input round-trips
    # exactly; a non-multiple is padded up by the encoder.
    model.eval()
    with torch.no_grad():
        audio = torch.randn(1, 1, 320 * 4)
        latent = model.encode(audio)
        recon = model(audio)
        print("audio:", tuple(audio.shape), "latent:", tuple(latent.shape),
              "recon:", tuple(recon.shape))
        assert latent.shape == (1, 96, 4)
        assert recon.shape == audio.shape
        odd_audio = torch.randn(1, 1, 1000)
        latent_odd = model.encode(odd_audio)
        recon_odd = model.decode(latent_odd, target_length=1000)
        assert latent_odd.shape[-1] == 4  # ceil(1000 / 320)
        assert recon_odd.shape == odd_audio.shape

    print("parameter budget verified: 42,000,000 (24,000,000 + 18,000,000)")


if __name__ == "__main__":
    main()
