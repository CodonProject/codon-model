"""Waveform and multi-resolution spectral reconstruction objectives."""
import torch
import torch.nn.functional as F


def spectral_loss(pred, target):
    """Average per-clip spectral convergence and compressed magnitude error."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        audio = torch.cat((pred.float().flatten(0, -2), target.float().flatten(0, -2)))
        losses = []
        for size in (256, 512, 1024):
            window = torch.hann_window(size, device=audio.device, dtype=audio.dtype)
            spectrum = torch.stft(
                audio, size, hop_length=size // 4, window=window,
                pad_mode="constant", return_complex=True, normalized=True,
            ).abs()
            estimate, reference = spectrum.chunk(2)
            # Floor the denominator for silent clips and quiet crop boundaries.
            denom = reference.flatten(1).norm(dim=1).clamp_min(
                1e-3 * reference[0].numel() ** 0.5
            )
            convergence = (estimate - reference).flatten(1).norm(dim=1) / denom
            log_error = F.l1_loss(torch.log1p(estimate * 100), torch.log1p(reference * 100))
            losses.append(convergence.mean() + log_error)
        return torch.stack(losses).mean()


def add_audio_options(parser):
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
    if not 0 <= args.latent_noise <= 1 or (args.latent_noise and not args.sphere):
        raise ValueError("--latent-noise requires --sphere and must be in [0, 1]")
    if not 0 <= args.variance_weight < float("inf") or min(args.recon_only_steps, args.ramp_steps) < 0:
        raise ValueError("Invalid variance weight or stage length")
    if not 0 < args.output_gain < float("inf"):
        raise ValueError("Invalid output gain")
    model.output_gain = args.output_gain
    if args.upsample != "transpose":
        from research.model import NearestCausalUpsample
        for i, block in enumerate(model.decoder.up_blocks):
            if i == 0 and args.upsample == "hybrid":
                continue
            block.up = NearestCausalUpsample(block)
    model.sphere = args.sphere
    model.latent_noise = args.latent_noise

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
    if count > 50_000_000:
        raise ValueError(f"Audio model exceeds 50M parameters: {count:,}")
    return count
