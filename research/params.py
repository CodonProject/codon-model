"""Analytic parameter budgets for the causal audio VAE research prototype.

The two counts below mirror the modules in :mod:`research.model` exactly.
Every parameter that carries a learned scalar/tensor is included; buffers
(e.g. attention masks) are not.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


# Chosen exact-budget configuration: 24,000,000 encoder + 18,000,000 decoder.
DEFAULT_ENCODER_CONFIG: Dict[str, object] = {
    "input_channels": 1,
    "stem_channels": (32, 96, 192),
    "model_dim": 320,
    "num_layers": 14,
    "num_heads": 5,
    "swiglu_hidden": 1312,
    "latent_dim": 96,
    "kernel_size": 7,
    "strides": (4, 4, 4, 5),
    "window_size": 64,
}

DEFAULT_DECODER_CONFIG: Dict[str, object] = {
    "latent_dim": 96,
    "model_dim": 704,
    "up_channels": (704, 576, 480, 320),
    "num_res_blocks": (2, 2, 1, 2),
    "strides": (5, 4, 4, 4),
    "kernel_size": 3,
    "final_kernel_size": 7,
    "output_channels": 1,
    "final_bias": False,
}

WIDE_DECODER_CONFIG = {
    **DEFAULT_DECODER_CONFIG,
    "model_dim": 896,
    "up_channels": (896, 672, 480, 320),
}


ENCODER_TARGET = 24_000_000
DECODER_TARGET = 18_000_000
TOTAL_TARGET = ENCODER_TARGET + DECODER_TARGET


def encoder_param_count(
    stem_channels: Sequence[int] = (32, 96, 192),
    model_dim: int = 320,
    num_layers: int = 14,
    swiglu_hidden: int = 1312,
    latent_dim: int = 96,
    kernel_size: int = 7,
    strides: Sequence[int] = (4, 4, 4, 5),
    input_channels: int = 1,
    **_: object,
) -> int:
    """Number of learnable parameters of the causal waveform encoder.

    Per causal-conv stem stage: ``k * in_ch * out_ch + out_ch`` (conv)
    plus ``2 * out_ch`` (LayerNorm).
    Per transformer layer: ``4 * d**2`` (bias-free QKV + output),
    ``3 * d * h`` (bias-free SwiGLU) and ``4 * d`` (two LayerNorms).
    Head: final LayerNorm ``2 * d``, projection ``d * latent + latent`` and a
    final LayerNorm on the latent ``2 * latent``.
    """
    p = 0
    in_ch = input_channels
    out_channels = tuple(stem_channels) + (model_dim,)
    if len(out_channels) != len(strides):
        raise ValueError("len(strides) must equal len(stem_channels) + 1")
    for out_ch, _stride in zip(out_channels, strides):
        p += kernel_size * in_ch * out_ch + out_ch + 2 * out_ch
        in_ch = out_ch
    p += num_layers * (
        4 * model_dim * model_dim
        + 4 * model_dim
        + 3 * model_dim * swiglu_hidden
    )
    p += 2 * model_dim
    p += model_dim * latent_dim + latent_dim
    p += 2 * latent_dim
    return p


def decoder_param_count(
    latent_dim: int = 96,
    model_dim: int = 704,
    up_channels: Sequence[int] = (704, 576, 480, 320),
    num_res_blocks: Sequence[int] = (2, 2, 1, 2),
    strides: Sequence[int] = (5, 4, 4, 4),
    kernel_size: int = 3,
    final_kernel_size: int = 7,
    output_channels: int = 1,
    final_bias: bool = False,
    **_: object,
) -> int:
    """Number of learnable parameters of the causal transposed-conv decoder.

    Input: ``latent * dec0 + dec0`` (Linear) + ``2 * dec0`` (LayerNorm).
    Each stage: ``in * out * (2 * stride) + out`` (ConvTranspose) +
    ``2 * out`` (LayerNorm) + ``res_i * (k * out**2 + 3 * out)`` residuals
    (kernel-3 Conv bias + LayerNorm).
    Final: ``final_kernel_size * last_channels * output_channels`` (no bias
    by default; a bias would break the exact 42M budget, see README).
    """
    if len(up_channels) != len(strides) or len(up_channels) != len(num_res_blocks):
        raise ValueError("up_channels, strides and num_res_blocks must align")
    p = latent_dim * model_dim + model_dim + 2 * model_dim
    in_ch = model_dim
    for c, stride, r in zip(up_channels, strides, num_res_blocks):
        p += in_ch * c * (2 * stride) + c + 2 * c
        p += r * (kernel_size * c * c + c + 2 * c)
        in_ch = c
    p += final_kernel_size * in_ch * output_channels
    if final_bias:
        p += output_channels
    return p


def find_encoder_configs(
    target: int = ENCODER_TARGET,
    model_dims: Sequence[int] = (256, 320, 384),
    layer_counts: Sequence[int] = range(10, 25),
    latent_dims: Sequence[int] = (64, 96, 128, 160, 192),
    stem_values: Sequence[int] = range(32, 257, 32),
    limit: int = 30,
) -> List[Tuple[int, Dict[str, object]]]:
    """Search exact encoder solutions with SwiGLU hidden dim multiple of 32."""
    solutions: List[Tuple[int, Dict[str, object]]] = []
    for d in model_dims:
        for layers in layer_counts:
            for latent in latent_dims:
                for c0 in stem_values:
                    for c1 in stem_values:
                        for c2 in stem_values:
                            cfg = dict(
                                stem_channels=(c0, c1, c2),
                                model_dim=d,
                                num_layers=layers,
                                latent_dim=latent,
                            )
                            # Solve the hidden size analytically instead of
                            # iterating over it.
                            fixed = encoder_param_count(
                                **cfg, swiglu_hidden=0
                            )
                            rem = target - fixed
                            denom = 3 * d * layers
                            if rem <= 0 or rem % denom:
                                continue
                            hidden = rem // denom
                            if hidden <= 0 or hidden > 4096 or hidden % 32:
                                continue
                            cfg["swiglu_hidden"] = hidden
                            score = (
                                abs(hidden - 4 * d)
                                + 2 * abs(layers - 14)
                                + 0.5 * abs(latent - 96)
                            )
                            solutions.append((score, cfg))
    solutions.sort(key=lambda item: item[0])
    return solutions[:limit]


def find_decoder_configs(
    target: int = DECODER_TARGET,
    latent_dims: Sequence[int] = (96, 128),
    batches: int = 400,
    batch_size: int = 20_000,
    max_res_blocks: int = 4,
    seed: int = 7,
    limit: int = 20,
) -> List[Tuple[int, Dict[str, object]]]:
    """Randomized exact search for the decoder budget.

    Channels are multiples of 16, ``dec0`` is a multiple of 16 in
    ``[384, 1536]``, channels are non-increasing and residual counts are in
    ``[0, max_res_blocks]``.  The final conv has no bias.
    """
    rng = np.random.default_rng(seed)
    found: List[Tuple[int, Dict[str, object]]] = []
    seen = set()
    for latent in latent_dims:
        for _ in range(batches):
            dec0 = rng.integers(384 // 16, 1536 // 16 + 1, batch_size) * 16
            up = rng.integers(48 // 16, 1024 // 16 + 1, (batch_size, 4)) * 16
            up = np.sort(up, axis=1)[:, ::-1]
            up = np.minimum(up, dec0[:, None])
            res = rng.integers(0, max_res_blocks + 1, (batch_size, 4))

            p = latent * dec0 + dec0 + 2 * dec0
            in_ch = dec0
            for i, stride in enumerate((5, 4, 4, 4)):
                c = up[:, i]
                r = res[:, i]
                p = p + in_ch * c * (2 * stride) + c + 2 * c
                p = p + r * (3 * c * c + 3 * c)
                in_ch = c
            p = p + 7 * in_ch
            for idx in np.where(p == target)[0]:
                cfg = dict(
                    latent_dim=int(latent),
                    model_dim=int(dec0[idx]),
                    up_channels=tuple(int(v) for v in up[idx]),
                    num_res_blocks=tuple(int(v) for v in res[idx]),
                    strides=(5, 4, 4, 4),
                )
                key = (
                    cfg["latent_dim"],
                    cfg["model_dim"],
                    cfg["up_channels"],
                    cfg["num_res_blocks"],
                )
                if key in seen:
                    continue
                seen.add(key)
                ideal = (704, (704, 576, 480, 320), (2, 2, 1, 2))
                score = (
                    abs(cfg["model_dim"] - ideal[0])
                    + 0.25
                    * sum(abs(a - b) for a, b in zip(cfg["up_channels"], ideal[1]))
                    + 4
                    * sum(abs(a - b) for a, b in zip(cfg["num_res_blocks"], ideal[2]))
                    + 100 * abs(cfg["latent_dim"] - 96)
                )
                found.append((int(score), cfg))
            if len(found) >= limit * 4:
                break
    found.sort(key=lambda item: item[0])
    return found[:limit]


if __name__ == "__main__":
    enc = encoder_param_count(**DEFAULT_ENCODER_CONFIG)
    dec = decoder_param_count(**DEFAULT_DECODER_CONFIG)
    print(f"default encoder: {enc:,}")
    print(f"default decoder: {dec:,}")
    print(f"total: {enc + dec:,}")
    assert enc == ENCODER_TARGET
    assert dec == DECODER_TARGET
    assert enc + dec == TOTAL_TARGET
