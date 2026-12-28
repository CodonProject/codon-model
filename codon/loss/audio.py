"""Multi-resolution waveform reconstruction losses."""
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
