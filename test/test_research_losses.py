import torch

from research.losses import spectral_loss
from research.model import CausalAudioVAE


def test_spectral_loss_short_silent_clips():
    target = torch.zeros(2, 1, 80)
    assert spectral_loss(target, target).item() == 0
    pred = torch.randn_like(target, requires_grad=True)
    loss = spectral_loss(pred, target)
    assert loss.item() > 0
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_bounded_noise_and_eval_projection():
    model = CausalAudioVAE()
    model.sphere = True
    model.latent_noise = 0.1
    z = torch.randn(2, 96, 8)
    clean = model.eval()._project(z)
    noisy = model.train()._project(z)
    assert torch.allclose(noisy.norm(dim=1), clean.norm(dim=1))
    assert (torch.cosine_similarity(clean, noisy, dim=1) >= 0.995 - 1e-6).all()
    assert not torch.equal(clean, noisy)
    assert torch.equal(clean, model.eval()._project(z))


def test_stage_and_temporal_variance():
    from types import SimpleNamespace
    from research.losses import stage_scale, variance_loss
    args = SimpleNamespace(recon_only_steps=2, ramp_steps=2)
    assert [stage_scale(args, i) for i in range(5)] == [0, 0, .5, 1, 1]
    assert variance_loss(torch.ones(1, 2, 4)) > 0
    assert variance_loss(torch.tensor([[[-1., 1.]]])) == 0


def test_wide_budget_and_streaming():
    import pytest
    from research.train import build_parser
    from research.losses import configure_audio, check_audio_budget
    from research.params import WIDE_DECODER_CONFIG, DEFAULT_ENCODER_CONFIG
    args = build_parser().parse_args(["--upsample", "hybrid", "--output-gain", "0.05"])
    model = CausalAudioVAE(encoder_config=DEFAULT_ENCODER_CONFIG,
                           decoder_config=WIDE_DECODER_CONFIG).eval()
    configure_audio(model, args)
    model.repa_head = torch.nn.Linear(96, 768, bias=False)
    assert check_audio_budget(model) == 49_670_880
    with torch.no_grad():
        z = torch.randn(1, 96, 3)
        state = model.decoder.init_state(1)
        streamed = torch.cat([model.decode_chunk(chunk, state) for chunk in z.split(1, -1)], -1)
        torch.testing.assert_close(model.decode(z), streamed, atol=1e-5, rtol=1e-4)
    model.extra = torch.nn.Linear(768, 768)
    with pytest.raises(ValueError, match="50M"):
        check_audio_budget(model)
