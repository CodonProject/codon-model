"""Search exact-budget encoder/decoder configurations analytically."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from .params import (
        DECODER_TARGET,
        DEFAULT_DECODER_CONFIG,
        DEFAULT_ENCODER_CONFIG,
        ENCODER_TARGET,
        decoder_param_count,
        encoder_param_count,
        find_decoder_configs,
        find_encoder_configs,
    )
except ImportError:  # support ``python research/search_params.py``
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from research.params import (
        DECODER_TARGET,
        DEFAULT_DECODER_CONFIG,
        DEFAULT_ENCODER_CONFIG,
        ENCODER_TARGET,
        decoder_param_count,
        encoder_param_count,
        find_decoder_configs,
        find_encoder_configs,
    )


def main() -> None:
    enc = encoder_param_count(**DEFAULT_ENCODER_CONFIG)
    dec = decoder_param_count(**DEFAULT_DECODER_CONFIG)
    print("chosen configuration")
    print("  encoder:", enc)
    print("  decoder:", dec)
    print("  total:  ", enc + dec)
    assert enc == ENCODER_TARGET and dec == DECODER_TARGET

    print("\nencoder alternatives (score-sorted, hidden multiple of 32):")
    for score, cfg in find_encoder_configs(limit=8):
        count = encoder_param_count(**cfg)
        print(f"  {count:,} | d={cfg['model_dim']} L={cfg['num_layers']} "
              f"h={cfg['swiglu_hidden']} stem={cfg['stem_channels']} "
              f"latent={cfg['latent_dim']} score={score:.1f}")

    print("\ndecoder alternatives (randomized exact search, final bias=False):")
    for score, cfg in find_decoder_configs(limit=8):
        count = decoder_param_count(**cfg)
        print(f"  {count:,} | latent={cfg['latent_dim']} dec0={cfg['model_dim']} "
              f"up={cfg['up_channels']} res={cfg['num_res_blocks']} "
              f"score={score:.1f}")


if __name__ == "__main__":
    main()
