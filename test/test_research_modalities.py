import pytest
import torch
from research import CausalAudioVAE, SpeakerAudioVAE, SpeakerEmbedder, TinyImageVAE, count_parameters
from research.losses import configure_audio
from research.train import build_parser


def test_reference_mask_and_gradients():
    model = SpeakerEmbedder()
    wave = torch.randn(2, 4800, requires_grad=True)
    speakers = model(wave, [3013, 4800])
    assert speakers.shape == (2, 192)
    torch.testing.assert_close(speakers.norm(dim=1), torch.ones(2))
    torch.testing.assert_close(speakers[:1], model(wave[:1, None, :3013]), atol=2e-5, rtol=1e-4)
    speakers[0, 0].backward()
    assert wave.grad[0, :3013].abs().sum() > 0
    assert wave.grad[0, 3013:].count_nonzero() == 0
    with pytest.raises(ValueError):
        model(wave, [0, 4000])


def test_conditioning_and_streaming():
    vae = CausalAudioVAE()
    configure_audio(vae, build_parser().parse_args(
        ["--upsample", "hybrid", "--sphere", "--output-gain", "0.05"]))
    model = SpeakerAudioVAE(vae).eval()
    assert count_parameters(model) == 44_534_976
    audio = torch.randn(1, 1, 1600)
    speaker = torch.nn.functional.normalize(torch.randn(1, 192))
    with torch.no_grad():
        torch.testing.assert_close(model(audio, speaker), vae(audio))
        for layer in model.affine:
            layer.weight.normal_(std=0.02)
        full = model(audio, speaker)
        assert not torch.allclose(full, model(audio, -speaker))
        state = vae.init_state(1)
        chunks = [model.forward_chunk(chunk, speaker, state)
                  for chunk in audio.split([100, 70, 563, 867], dim=-1)]
        torch.testing.assert_close(torch.cat(chunks, -1), full, atol=2e-5, rtol=1e-4)

    vae.requires_grad_(False)
    model.train()
    reference = torch.randn(1, 4800)
    model(audio, model.embedder(reference)).square().mean().backward()
    assert all(layer.weight.grad.abs().sum() > 0 for layer in model.affine)
    assert model.embedder.out[-1].weight.grad.abs().sum() > 0


def test_image_vae_odd_sizes_and_kl():
    model = TinyImageVAE(channels=(32, 32, 48, 64, 64), depth=1)
    x = torch.randn(2, 3, 37, 137)
    y, p = model(x)
    assert y.shape == x.shape and p.mean.shape == (2, 32, 3, 9)
    assert y.abs().max() <= 1 and p.kl() >= 0
    assert not torch.equal(p.sample(), p.sample())
    (y.abs().mean() + 1e-4 * p.kl()).backward()
    assert all(param.grad is not None and param.grad.isfinite().all() for param in model.parameters())
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x)[0], model.decode(p.mean, x.shape[-2:]))
    with pytest.raises(ValueError):
        model.decode(p.mean, (64, 64))


def test_image_default_shape():
    model = TinyImageVAE().eval()
    assert count_parameters(model) == 26_243_523
    with torch.no_grad():
        image = torch.randn(1, 3, 256, 256)
        recon, posterior = model(image)
        assert posterior.mean.shape == (1, 32, 16, 16)
        assert recon.shape == image.shape

