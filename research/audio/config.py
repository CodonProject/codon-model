"""Resolve model presets and local configuration overrides."""

import json
from typing import Any, Dict, Mapping, Optional

import torch

from codon.block.vae import audio_vae_configs
from research.params import WIDE_DECODER_CONFIG


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return device


def parse_json_mapping(
    text: Optional[str], name: str, base: Mapping[str, Any]
) -> Dict[str, Any]:
    result = dict(base)
    if text is None:
        return result
    try:
        override = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--{name}-config is not valid JSON: {exc}") from exc
    if not isinstance(override, dict):
        raise SystemExit(f"--{name}-config must be a JSON object")
    result.update(override)
    return result


def resolve_audio_configs(args):
    size = getattr(args, "model_size", "42m")
    enc, dec = audio_vae_configs(size)
    if args.decoder_size == "wide":
        if size != "42m":
            raise ValueError("--decoder-size wide applies only to the legacy 42m model")
        dec = WIDE_DECODER_CONFIG
    return (
        parse_json_mapping(args.encoder_config, "encoder", enc),
        parse_json_mapping(args.decoder_config, "decoder", dec),
    )
