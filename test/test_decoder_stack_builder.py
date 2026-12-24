'''Tests for the decoder stack builder and direct Engram/Stack interoperability.'''
import pytest
import torch

from codon.block import DecoderLayer, DecoderLayerConfig, Engram, EngramConfig, Stack
from codon.block import build_decoder_stack


def _layer_config(**kwargs):
    values = dict(
        model_dim=16,
        num_heads=2,
        num_kv_heads=1,
        dropout=0.0,
        attn='mha',
        ffn='mlp',
        ffn_kwargs={'hidden_features': 32},
    )
    values.update(kwargs)
    return DecoderLayerConfig(**values)


def _engram_config(**kwargs):
    values = dict(
        vocab_size=32,
        hidden_size=16,
        ngram_orders=(2,),
        num_heads=2,
        head_dim=4,
        table_size=11,
        conv_kernel=2,
        conv_dilation=1,
    )
    values.update(kwargs)
    return EngramConfig(**values)


def test_engram_output_is_stack_compatible_without_adapter():
    engram = Engram(_engram_config()).eval()
    x = torch.randn(2, 5, 16)
    ids = torch.randint(0, 32, (2, 5))

    direct = engram(x, input_ids=ids)
    stacked = Stack([engram])(x, input_ids=ids)

    assert stacked.output.shape == (2, 5, 16)
    torch.testing.assert_close(stacked.output, direct.hidden_states)
    torch.testing.assert_close(direct.output, direct.hidden_states)


def test_build_decoder_stack_inserts_engram_after_decoder_layer():
    stack = build_decoder_stack(
        _layer_config(),
        num_layers=4,
        engram_config=_engram_config(),
        engram_layers=(1,),
    )

    assert isinstance(stack, Stack)
    assert len(stack) == 5
    assert isinstance(stack[0], DecoderLayer)
    assert isinstance(stack[1], DecoderLayer)
    assert isinstance(stack[2], Engram)
    assert isinstance(stack[3], DecoderLayer)
    assert isinstance(stack[4], DecoderLayer)
    assert stack.final_norm is not None

    x = torch.randn(2, 5, 16)
    ids = torch.randint(0, 32, (2, 5))
    document_ids = torch.zeros(2, 5, dtype=torch.long)
    with torch.no_grad():
        out = stack(x, input_ids=ids, document_ids=document_ids)
    assert out.output.shape == (2, 5, 16)

    cache = stack.alloc_cache()
    assert set(cache.keys()) == {0, 1, 3, 4}


def test_config_build_stack_defaults_to_one_layer():
    stack = _layer_config().build_stack()
    assert len(stack) == 1
    assert isinstance(stack[0], DecoderLayer)
    assert stack.final_norm is not None


def test_build_decoder_stack_accepts_per_layer_configs():
    configs = [
        _layer_config(),
        _layer_config(ffn='swiglu'),
    ]
    stack = build_decoder_stack(configs, final_norm=False)
    assert len(stack) == 2
    assert stack.final_norm is None
    assert isinstance(stack[0], DecoderLayer)
    assert isinstance(stack[1], DecoderLayer)


def test_build_decoder_stack_validates_inputs():
    with pytest.raises(ValueError, match='num_layers'):
        build_decoder_stack(_layer_config())
    with pytest.raises(ValueError, match='at least one'):
        build_decoder_stack([], final_norm=False)
    with pytest.raises(ValueError, match='does not match'):
        build_decoder_stack([_layer_config(), _layer_config()], num_layers=3)
    with pytest.raises(TypeError, match='config\\[1\\]'):
        build_decoder_stack([_layer_config(), object()])
    with pytest.raises(ValueError, match='share the same model_dim'):
        build_decoder_stack([
            _layer_config(),
            DecoderLayerConfig(model_dim=24, num_heads=2, num_kv_heads=1, dropout=0.0),
        ])


def test_build_decoder_stack_validates_engram_options():
    with pytest.raises(ValueError, match='engram_config is None'):
        build_decoder_stack(_layer_config(), num_layers=2, engram_layers=(1,))
    with pytest.raises(ValueError, match='engram_layers is empty'):
        build_decoder_stack(
            _layer_config(), num_layers=2, engram_config=_engram_config(),
        )
    with pytest.raises(ValueError, match='out of range'):
        build_decoder_stack(
            _layer_config(), num_layers=2,
            engram_config=_engram_config(), engram_layers=(2,),
        )
    with pytest.raises(ValueError, match='duplicate'):
        build_decoder_stack(
            _layer_config(), num_layers=2,
            engram_config=_engram_config(), engram_layers=(1, 1),
        )
    with pytest.raises(ValueError, match='hidden_size'):
        build_decoder_stack(
            _layer_config(), num_layers=2,
            engram_config=_engram_config(hidden_size=24), engram_layers=(1,),
        )


def test_build_decoder_stack_rejects_engram_between_stateful_layers():
    stateful = _layer_config(residual='hyper')
    with pytest.raises(ValueError, match='stateful'):
        build_decoder_stack(
            stateful, num_layers=2,
            engram_config=_engram_config(), engram_layers=(0,),
        )
    # Stack must see stateful layers consecutively, so the final stateful layer
    # cannot be followed by an Engram either.
    with pytest.raises(ValueError, match='stateful'):
        build_decoder_stack(
            stateful, num_layers=2,
            engram_config=_engram_config(), engram_layers=(1,),
        )
