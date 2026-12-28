"""Tests for the parameterizable formal CausalAudioVAE components."""

import pytest
import torch

from codon.block import (
    CausalConvState,
    CausalResidualBlock,
    CausalSelfAttention,
    CausalTransformerBlock,
    CausalUpsampleBlock,
    CausalUpsampleState,
    SwiGLUFFN,
)
from codon.block.vae import (
    CausalAudioDecoderState,
    CausalAudioEncoderState,
    CausalAudioVAE,
    CausalAudioVAEDecoder,
    CausalAudioVAEEncoder,
    CausalAudioVAEOutput,
    CausalAudioVAEState,
    DEFAULT_DECODER_CONFIG,
    DEFAULT_ENCODER_CONFIG,
    count_parameters,
)
from codon.model.cache import KVLayerCache


def test_block_vae_package_exports():
    import codon.block as block_pkg
    import codon.block.vae as vae_pkg

    expected = {
        'TinyImageVAE', 'ImagePosterior', 'SpeakerEmbedder', 'NearestCausalUpsample',
        'align_reconstruction', 'audio_vae_configs',
        'CausalAudioDecoderState',
        'CausalAudioEncoderState',
        'CausalAudioVAE',
        'CausalAudioVAEDecoder',
        'CausalAudioVAEEncoder',
        'CausalAudioVAEOutput',
        'CausalAudioVAEState',
        'CausalResidualBlock',
        'CausalUpsampleBlock',
        'CausalUpsampleState',
        'CausalSelfAttention',
        'CausalTransformerBlock',
        'DEFAULT_DECODER_CONFIG',
        'DEFAULT_ENCODER_CONFIG',
        'SwiGLUFFN',
        'count_parameters',
    }
    assert set(vae_pkg.__all__) == expected
    for name in expected:
        assert getattr(vae_pkg, name) is getattr(block_pkg, name)
        assert name in block_pkg.__all__


TINY_ENCODER = dict(
    input_channels=1,
    stem_channels=(8, 12),
    model_dim=16,
    num_layers=2,
    num_heads=2,
    swiglu_hidden=24,
    latent_dim=8,
    kernel_size=3,
    strides=(2, 4, 5),
    window_size=4,
)
TINY_DECODER = dict(
    latent_dim=8,
    model_dim=12,
    up_channels=(12, 8, 6),
    num_res_blocks=(1, 1, 1),
    strides=(5, 4, 2),
    kernel_size=3,
    final_kernel_size=3,
    output_channels=1,
    final_bias=False,
)


def _tiny_vae(**decoder_overrides):
    decoder = {**TINY_DECODER, **decoder_overrides}
    return CausalAudioVAE(encoder_config=TINY_ENCODER, decoder_config=decoder)


def test_formal_exports_and_default_parameter_count():
    model = CausalAudioVAE()
    counts = model.parameter_counts()
    assert counts == {"encoder": 24_000_000, "decoder": 18_000_000, "total": 42_000_000}
    assert count_parameters(model) == 42_000_000
    assert model.hop_length == 320
    assert model.latent_dim == 96
    assert model.latent_channels == 96
    assert isinstance(model.encoder, CausalAudioVAEEncoder)
    assert isinstance(model.decoder, CausalAudioVAEDecoder)
    assert set(DEFAULT_ENCODER_CONFIG) >= {"model_dim", "strides", "window_size"}
    assert set(DEFAULT_DECODER_CONFIG) >= {"model_dim", "up_channels", "strides"}


def test_forward_contract_and_decode_accepts_output():
    model = _tiny_vae().eval()
    x = torch.randn(2, 1, 123)
    with torch.no_grad():
        out = model(x)
    assert isinstance(out, CausalAudioVAEOutput)
    assert out.reconstruction.shape == x.shape
    assert out.latent.shape == (2, 8, 4)
    assert out.aux["length"] == 123
    assert out.aux["frames"] == 4
    encoded = model.encode(x)
    assert isinstance(encoded, CausalAudioVAEOutput)
    assert encoded.latent.shape == out.latent.shape
    decoded = model.decode(encoded)
    assert decoded.shape == (2, 1, 160)
    assert torch.equal(decoded, model.decode(encoded.latent))
    with pytest.raises(ValueError):
        model.decode(CausalAudioVAEOutput())


def test_sample_rate_validation_and_preprocess_padding():
    x = torch.randn(1, 1, 307)
    model = _tiny_vae()
    padded = model.preprocess(x, sample_rate=None)
    assert padded.shape[-1] == 320
    with pytest.raises(ValueError):
        model.preprocess(x, sample_rate=8000)
    with pytest.raises(ValueError):
        model(x, sample_rate=8000)
    model_no_sr = _tiny_vae()
    model_no_sr.sample_rate = None
    assert model_no_sr.preprocess(x, sample_rate=8000).shape[-1] == 320


def test_config_option_matrix():
    """Every structural option can be varied without changing the forward contract."""
    encoder = dict(
        TINY_ENCODER,
        activation=None,
        dropout=0.1,
        attn_dropout=0.0,
        qk_norm=True,
        use_gate=True,
        attention_bias=True,
        mlp_bias=True,
        mlp_ratio=3.0,
        num_kv_heads=1,
        rope_dim=4,
        stem_dilation=2,
        stem_groups=1,
        stem_bias=False,
        stem_weight_norm=True,
        latent_bias=False,
    )
    decoder = dict(
        TINY_DECODER,
        activation=None,
        final_bias=True,
        upsample_kernel_size=6,
        upsample_dilation=1,
        upsample_groups=1,
        upsample_bias=False,
        upsample_weight_norm=True,
        res_dilation=2,
        res_groups=1,
        res_bias=False,
        res_weight_norm=True,
        residual_scale=0.5,
        latent_bias=False,
        final_weight_norm=True,
    )
    model = CausalAudioVAE(
        encoder_config=encoder, decoder_config=decoder, sample_rate=None,
    )
    out = model(torch.randn(1, 1, 161))
    assert out.reconstruction.shape == (1, 1, 161)
    assert out.latent.shape == (1, 8, 5)


def test_attention_and_mlp_still_shapes_with_options():
    attn = CausalSelfAttention(32, 4, window_size=5, num_kv_heads=2, qk_norm=True)
    x = torch.randn(2, 9, 32)
    assert attn(x).shape == x.shape
    block = CausalTransformerBlock(
        32, 4, swiglu_hidden=48, window_size=5, attention_bias=True, mlp_bias=True,
        qk_norm=True, use_gate=True, residual_scale=0.5,
    )
    assert block(x).shape == x.shape
    ffn = SwiGLUFFN(32, mlp_ratio=2.0, bias=True, dropout=0.0)
    assert ffn(torch.randn(2, 9, 32)).shape == (2, 9, 32)


def test_windowed_transformer_block_matches_between_prefill_and_cache():
    torch.manual_seed(0)
    block = CausalTransformerBlock(32, 4, swiglu_hidden=48, window_size=4).eval()
    x = torch.randn(2, 13, 32)
    with torch.no_grad():
        full = block(x)
        cache = KVLayerCache()
        streamed = torch.cat(
            [block(x[:, :5], past_key_value=cache), block(x[:, 5:], past_key_value=cache)],
            dim=1,
        )
    assert torch.allclose(full, streamed, atol=1e-5)


def test_causal_residual_block_1d_and_2d_with_streaming():
    torch.manual_seed(0)
    block = CausalResidualBlock(16, kernel_size=3, dilation=2).eval()
    x = torch.randn(2, 16, 25)
    state = block.init_state(2)
    with torch.no_grad():
        full = block(x)
        parts = []
        for a, b in [(0, 7), (7, 8), (8, 25)]:
            parts.append(block(x[..., a:b], state=state))
        streamed = torch.cat(parts, dim=-1)
    assert torch.allclose(full, streamed, atol=1e-5)
    block2 = CausalResidualBlock(8, dim=2, groups=2, kernel_size=3)
    assert block2(torch.randn(2, 8, 5, 7)).shape == (2, 8, 5, 7)


def test_causal_upsample_block_streaming():
    torch.manual_seed(0)
    block = CausalUpsampleBlock(8, 12, stride=4, num_res_blocks=2).eval()
    x = torch.randn(2, 8, 11)
    state = block.init_state(2)
    with torch.no_grad():
        full = block(x)
        parts = [block(x[..., :4], state=state), block(x[..., 4:], state=state)]
        streamed = torch.cat(parts, dim=-1)
    assert full.shape == (2, 12, 44)
    assert torch.allclose(full, streamed, atol=1e-5)


def test_causal_upsample_block_custom_upsample_options():
    torch.manual_seed(0)
    block = CausalUpsampleBlock(
        8, 12, stride=4, num_res_blocks=1, kernel_size=3, dilation=2,
        upsample_kernel_size=6, upsample_dilation=2, upsample_bias=False,
        upsample_weight_norm=True,
    ).eval()
    x = torch.randn(2, 8, 11)
    out = block(x)
    assert out.shape == (2, 12, 44)


def test_full_vs_streaming_encoder_decoder_and_reset_to():
    torch.manual_seed(0)
    model = _tiny_vae().eval()
    x = torch.randn(2, 1, 327)
    with torch.no_grad():
        direct = model.decode(model.encode(x).latent)
        out = model(x)
    assert torch.allclose(out.reconstruction, direct[..., :327], atol=1e-6)

    state = model.init_state(2)
    assert isinstance(state, CausalAudioVAEState)
    assert isinstance(state.encoder, CausalAudioEncoderState)
    assert isinstance(state.decoder, CausalAudioDecoderState)
    with torch.no_grad():
        enc_parts = []
        for a, b in [(0, 37), (37, 88), (88, 327)]:
            enc_parts.append(model.encode_chunk(x[..., a:b], state.encoder))
        latent_stream = torch.cat(enc_parts, dim=-1)
        assert torch.allclose(latent_stream, model.encode(x).latent, atol=1e-5)

        state2 = model.init_state(2)
        latent_full = model.encode(x).latent
        wave_parts = []
        for i in range(latent_full.shape[-1]):
            wave_parts.append(
                model.decode_chunk(latent_full[:, :, i:i + 1], state2.decoder)
            )
        wave_stream = torch.cat(wave_parts, dim=-1)
        assert torch.allclose(wave_stream, direct, atol=1e-5)

        # reset restores fresh initial streaming state
        state.encoder.reset()
        again = model.encode_chunk(x[..., :37], state.encoder)
        assert torch.allclose(again, enc_parts[0], atol=1e-5)

    # Wrong batch size is rejected; to() tracks dtype/device switches.
        with pytest.raises(ValueError):
            model.encode_chunk(x[:1], model.init_state(2).encoder)
        state = model.init_state(2).to(dtype=torch.float64)
        model = model.double()
        with torch.no_grad():
            latent = model.encode_chunk(x.double()[..., :37], state.encoder)
    assert latent.shape == (2, 8, 1)


def test_forward_chunk_streams_whole_pipeline():
    torch.manual_seed(0)
    model = _tiny_vae().eval()
    x = torch.randn(1, 1, 327)
    with torch.no_grad():
        state = model.init_state(1)
        parts = [
            model.forward_chunk(x[..., a:b], state)
            for a, b in [(0, 50), (50, 51), (51, 200), (200, 327)]
        ]
    streamed = torch.cat(parts, dim=-1)
    assert streamed.shape[-1] == 360
    assert torch.allclose(streamed[..., :327], model(x).reconstruction, atol=1e-5)


def test_streaming_state_validation_errors():
    model = _tiny_vae()
    x = torch.randn(1, 1, 10)
    with pytest.raises(TypeError):
        model.forward_chunk(x, "not a state")
    state = model.init_state(2)
    with pytest.raises(ValueError):
        model.encode_chunk(x, state.encoder)
    with pytest.raises(ValueError):
        model.decode_chunk(torch.randn(2, 8, 1), state.decoder, target_length=-1)
    # state containers expose reset and to
    assert isinstance(state.encoder.to(dtype=torch.float32), CausalAudioEncoderState)
    assert isinstance(state.decoder.to(dtype=torch.float32), CausalAudioDecoderState)
    up = CausalUpsampleBlock(8, 12, stride=2, num_res_blocks=1)
    up_state = up.init_state(1)
    assert isinstance(up_state, CausalUpsampleState)
    assert isinstance(up_state.up, type(up.up.init_state(1)))
    assert all(isinstance(s, CausalConvState) for s in up_state.res)


def test_invalid_constructor_arguments_rejected():
    with pytest.raises(ValueError):
        CausalAudioVAEEncoder(model_dim=16, num_heads=2, num_layers=1, strides=())
    with pytest.raises(ValueError):
        CausalAudioVAEEncoder(model_dim=15, num_heads=2, num_layers=1, strides=(2,))
    with pytest.raises(ValueError):
        CausalAudioVAEDecoder(up_channels=(8,), strides=(0,))
    with pytest.raises(ValueError):
        CausalAudioVAEDecoder(up_channels=(8, 8), strides=(2,), num_res_blocks=(-1, -1))
    with pytest.raises(ValueError):
        CausalResidualBlock(8, dim=4)
    with pytest.raises(ValueError):
        CausalTransformerBlock(16, 3)


def test_default_counts_match_research_configs():
    model = CausalAudioVAE(
        encoder_config=DEFAULT_ENCODER_CONFIG, decoder_config=DEFAULT_DECODER_CONFIG,
    )
    counts = model.parameter_counts()
    assert counts["encoder"] == 24_000_000
    assert counts["decoder"] == 18_000_000
    assert counts["total"] == 42_000_000


def test_research_compatibility_wrapper():
    from research import CausalAudioVAE as ResearchVAE, count_parameters as research_count

    model = ResearchVAE(
        dict(TINY_ENCODER, window_size=4), dict(TINY_DECODER, final_bias=False),
    )
    out = model(torch.randn(1, 1, 81))
    assert isinstance(out, torch.Tensor)
    encoded = model.encode(torch.randn(1, 1, 81))
    assert isinstance(encoded, torch.Tensor) and encoded.shape[-1] == 3
    assert isinstance(model.decode(encoded), torch.Tensor)
    assert research_count(model) == count_parameters(model)
