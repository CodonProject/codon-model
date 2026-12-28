import pytest
import torch

from codon.block import CausalAudioVAE, SpeakerEmbedder, TinyImageVAE, audio_vae_configs
from codon.pipeline.audio import AudioAutoencoderConfig, AudioAutoencoderPipeline
from research import train_pipeline
from start.tiny_audio_codec import TinyAudioCodec
from start.train_audio import parse_args


@pytest.mark.parametrize("size,count,latent", [
    ("196m", 195410176, 768), ("128m", 127858432, 128),
    ("96m", 95878880, 128), ("64m", 63900672, 128),
])
def test_codec_presets(size, count, latent):
    with torch.device("meta"):
        model = TinyAudioCodec(size)
    assert model.parameter_counts()["total"] == count
    assert model.latent_dim == latent and model.hop_length == 320
    assert count + latent * 768 <= int(size[:-1]) * 1_000_000


def test_public_research_aliases():
    import research
    assert research.TinyImageVAE is TinyImageVAE
    assert research.SpeakerEmbedder is SpeakerEmbedder
    assert audio_vae_configs("42m")[0]["latent_dim"] == 96
    with pytest.raises(ValueError):
        CausalAudioVAE(preset="128m", encoder_config={})


def test_cuda_oom_retry_only_for_fresh_run(monkeypatch, tmp_path):
    attempts = []

    def run(args, factory):
        attempts.append(args.model_size)
        if len(attempts) < 3:
            raise torch.cuda.OutOfMemoryError("synthetic OOM")
        return 0

    monkeypatch.setattr(train_pipeline, "_train", run)
    monkeypatch.setattr(train_pipeline, "resolve_device", lambda _: torch.device("cuda"))
    opts = ["--model-size", "auto", "--output-dir", str(tmp_path)]
    assert train_pipeline.main(opts) == 0
    assert attempts == ["128m", "96m", "64m"]
    with pytest.raises(SystemExit):
        train_pipeline.main(opts + ["--resume", "existing.pt"])


def test_streaming_pipeline_and_checkpoint(tmp_path):
    enc = dict(stem_channels=(8,), strides=(4, 4), model_dim=32, num_heads=2,
               num_layers=1, swiglu_hidden=64, latent_dim=16)
    dec = dict(model_dim=32, up_channels=(32, 16), strides=(4, 4),
               num_res_blocks=(1, 1), latent_dim=16)
    model = TinyAudioCodec(encoder_config=enc, decoder_config=dec).eval()
    config = AudioAutoencoderConfig(device="cpu", sample_rate=16000, spectral_weight=0.1,
                                    autoencoder_type="causal_audio_vae", use_progress=False)
    pipeline = AudioAutoencoderPipeline(config, model=model)
    x = torch.randn(1, 1, 320)
    delayed = torch.nn.functional.pad(x[..., :-16], (16, 0))
    assert pipeline._recon_loss(delayed, x).item() == 0
    path = tmp_path / "last.pt"
    torch.save({"payload": {"codec_config": model.codec_config, "ema": model.state_dict(),
                            "optimizers": {}, "research_args": {"model_size": "128m"}}}, path)
    loaded = TinyAudioCodec.from_checkpoint(path)
    args = parse_args(["--ckpt-dir", str(tmp_path)])
    assert args.resume == str(path)
    with torch.no_grad():
        state = loaded.init_state(1)
        streamed = torch.cat([loaded.forward_chunk(part, state) for part in x.split(80, -1)], -1)
        torch.testing.assert_close(streamed, model(x).reconstruction, atol=1e-5, rtol=1e-4)
