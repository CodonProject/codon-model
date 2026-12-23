'''Tests for the DIY Transformer encoder layer and stack.'''
import pytest
import torch
import torch.nn as nn

from codon.block import (
    DecoderLayer,
    EncoderLayer,
    MultiHeadAttention,
    TransformerEncoder,
    TransformerEncoderOutput,
)
from codon.block.mlp import MLP


def _tiny(**extra):
    kw = dict(model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0)
    kw.update(extra)
    return kw


def _manual_pre_norm(layer, x):
    '''Reference forward for a pre-norm decoder/encoder layer.'''
    h = x + layer.dropout(layer.attn(layer.attn_norm(x)).output)
    return h + layer.mlp(layer.fn_norm(h))


def test_encoder_layer_bidirectional_by_default():
    torch.manual_seed(0)
    layer = EncoderLayer(**_tiny())
    layer.eval()
    assert isinstance(layer, DecoderLayer)
    assert layer.attn.is_causal is False

    x = torch.randn(2, 6, 32)
    out = layer(x)
    torch.testing.assert_close(out.output, _manual_pre_norm(layer, x))

    # Changing the last token must affect the first position: attention is bidirectional.
    x2 = x.clone()
    x2[:, -1] += 1.0
    out2 = layer(x2)
    assert not torch.allclose(out.output[:, 0], out2.output[:, 0])


def test_decoder_layer_stays_causal_and_accepts_override():
    torch.manual_seed(0)
    decoder = DecoderLayer(**_tiny())
    decoder.eval()
    assert decoder.attn.is_causal is True

    encoder = EncoderLayer(**_tiny(), is_causal=True)
    encoder.eval()
    assert encoder.attn.is_causal is True

    x = torch.randn(2, 6, 32)
    x2 = x.clone()
    x2[:, -1] += 1.0
    for layer in (decoder, encoder):
        out = layer(x).output
        out2 = layer(x2).output
        torch.testing.assert_close(out[:, 0], out2[:, 0])


def test_encoder_layer_padding_mask():
    torch.manual_seed(0)
    layer = EncoderLayer(**_tiny())
    layer.eval()
    x = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5)
    mask[1, 3:] = 0

    out = layer(x, attention_mask=mask).output
    perturbed = x.clone()
    perturbed[1, 3:] = torch.randn_like(perturbed[1, 3:]) * 10
    out_perturbed = layer(perturbed, attention_mask=mask).output
    torch.testing.assert_close(out[1, :3], out_perturbed[1, :3])

    # An all-ones mask is the same as no mask.
    torch.testing.assert_close(layer(x, attention_mask=torch.ones(2, 5)).output, layer(x).output)
    # Bool masks work too.
    torch.testing.assert_close(
        layer(x, attention_mask=mask.bool()).output, out
    )


def test_encoder_layer_accepts_ready_made_modules():
    torch.manual_seed(0)
    attn = MultiHeadAttention(hidden_size=32, num_heads=4, num_kv_heads=2, dropout=0.0, is_causal=False)
    ffn = MLP(32, 64)
    layer = EncoderLayer(attn=attn, ffn=ffn)
    layer.eval()
    assert layer.attn is attn
    assert layer.mlp is ffn
    assert layer.model_dim == 32
    assert layer.num_heads == 4
    assert layer.num_kv_heads == 2
    x = torch.randn(2, 3, 32)
    assert layer(x).output.shape == (2, 3, 32)


def test_transformer_encoder_stack_outputs():
    torch.manual_seed(0)
    enc = TransformerEncoder(**_tiny(num_layers=2))
    enc.eval()
    assert len(enc.layers) == 2
    assert all(isinstance(layer, EncoderLayer) for layer in enc.layers)
    assert all(layer.attn.is_causal is False for layer in enc.layers)
    assert enc.norm is not None

    x = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5)
    mask[0, 4] = 0
    out = enc(x, attention_mask=mask, output_attentions=True, output_hidden_states=True)
    assert isinstance(out, TransformerEncoderOutput)
    assert out.output.shape == (2, 5, 32)
    assert len(out.attention_weights) == 2
    for weights in out.attention_weights:
        assert weights.shape == (2, 4, 5, 5)
    assert len(out.hidden_states) == 3
    torch.testing.assert_close(out.hidden_states[0], x)
    torch.testing.assert_close(out.output, enc.norm(out.hidden_states[-1]))
    assert out.aux_loss is None


def test_transformer_encoder_without_final_norm_and_with_bypassed_modules():
    torch.manual_seed(0)
    enc = TransformerEncoder(**_tiny(num_layers=1), final_norm=False)
    enc.eval()
    assert enc.norm is None
    x = torch.randn(2, 4, 32)
    torch.testing.assert_close(enc(x).output, enc.layers[0](x).output)

    # A prebuilt layer list is used as-is.
    layers = [
        EncoderLayer(**_tiny()),
        EncoderLayer(attn=MultiHeadAttention(32, 4, num_kv_heads=2, is_causal=False), ffn=MLP(32, 64)),
    ]
    enc2 = TransformerEncoder(layers=layers)
    enc2.eval()
    assert enc2.model_dim == 32
    assert enc2.layers[0] is layers[0] and enc2.layers[1] is layers[1]
    assert enc2(x).output.shape == (2, 4, 32)


def test_transformer_encoder_rejects_bad_layer_specs():
    with pytest.raises(ValueError, match='at least one layer'):
        TransformerEncoder(layers=[])
    with pytest.raises(ValueError, match='cannot be shared'):
        TransformerEncoder(
            model_dim=32, num_heads=4, num_kv_heads=2, num_layers=2,
            attn=MultiHeadAttention(32, 4, is_causal=False),
        )


def test_transformer_encoder_moe_aux_loss_and_gradient_checkpointing():
    torch.manual_seed(0)
    enc = TransformerEncoder(
        **_tiny(num_layers=2),
        ffn='moe',
        ffn_kwargs={
            'top_k': 1, 'num_experts': 2, 'use_aux_loss': True,
            'mlp_ratio': 2.0, 'bias': False, 'dropout': 0.0,
        },
    )
    enc.train()
    x = torch.randn(2, 4, 32, requires_grad=True)
    out = enc(x)
    assert out.aux_loss is not None and out.aux_loss.requires_grad
    (out.output.sum() + out.aux_loss).backward()
    assert x.grad is not None
    assert enc.layers[0].moe.gate.weight.grad is not None

    enc.set_checkpoint(True)
    assert all(layer.gradient_checkpointing for layer in enc.layers)
    enc.zero_grad()
    x2 = torch.randn(2, 3, 32, requires_grad=True)
    out2 = enc(x2)
    out2.output.sum().backward()
    assert x2.grad is not None
