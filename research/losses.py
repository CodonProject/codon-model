"""Waveform and multi-resolution spectral reconstruction objectives."""
from codon.loss.audio import spectral_loss
import torch.nn.functional as F


def add_audio_options(parser, allow_auto=False):
    sizes = ("42m", "64m", "96m", "128m", "196m") + (("auto",) if allow_auto else ())
    parser.add_argument("--model-size", type=str.lower, choices=sizes, default="42m")
    parser.add_argument("--upsample", choices=("transpose", "nearest", "hybrid"), default="transpose")
    parser.add_argument("--output-gain", type=float, default=1.0)
    parser.add_argument("--variance-weight", type=float, default=0.0)
    parser.add_argument("--recon-only-steps", type=int, default=0)
    parser.add_argument("--ramp-steps", type=int, default=0)
    parser.add_argument("--spectral-weight", type=float, default=0.1)
    parser.add_argument("--sphere", action="store_true", help="Project frames to radius sqrt(C)")
    parser.add_argument("--latent-noise", type=float, default=0.0,
                        help="Maximum training perturbation angle in radians (requires --sphere)")


def configure_audio(model, args):
    if not 0 <= args.spectral_weight < float("inf"):
        raise ValueError("--spectral-weight must be finite and nonnegative")
    if not 0 <= args.variance_weight < float("inf") or min(args.recon_only_steps, args.ramp_steps) < 0:
        raise ValueError("Invalid variance weight or stage length")
    model.configure_audio(args.upsample, args.sphere, args.latent_noise, args.output_gain)
    model.audio_budget = max(50, int(getattr(args, "model_size", "42m")[:-1])) * 1_000_000


def stage_scale(args, step):
    if step < args.recon_only_steps:
        return 0.0
    return min(1.0, (step - args.recon_only_steps + 1) / max(1, args.ramp_steps))


def variance_loss(latent):
    # Require temporal variation even with a single utterance per batch.
    std = (latent.float().var(dim=-1, unbiased=False) + 1e-4).sqrt()
    return F.relu(0.5 - std).mean()


def check_audio_budget(model):
    # Includes optional training heads. The external teacher is never registered here.
    count = sum(p.numel() for p in model.parameters())
    base = getattr(model, "vae", model)
    limit = getattr(base, "audio_budget", 50_000_000)
    if count > limit:
        raise ValueError(f"Audio model exceeds {limit // 1_000_000}M parameters: {count:,}")
    return count
