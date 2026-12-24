from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from codon.block import DecoderLayer, Stack, StackOutput, TransformerEncoder
from codon.model.cache import ModelCache
from codon.model.sampler import Sampler
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput


def test_stack_of_tensors_with_final_norm_and_hidden_states():
    torch.manual_seed(0)
    layers = [nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4)]
    norm = nn.LayerNorm(4)
    stack = Stack(layers, final_norm=norm)
    x = torch.randn(2, 3, 4)

    out = stack(x, output_hidden_states=True)

    assert isinstance(out, StackOutput)
    expected_hidden = [x]
    y = x
    for layer in layers:
        y = layer(y)
        expected_hidden.append(y)
    assert len(out.hidden_states) == 4
    for got, expected in zip(out.hidden_states, expected_hidden):
        assert torch.allclose(got, expected)
    assert torch.allclose(out.output, norm(expected_hidden[-1]))
    assert out.aux_loss is None
    assert out.attention_weights is None
    assert out.past_key_values is None
    assert out.residual_state is None


class Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, hidden_states):
        return hidden_states * self.factor


class MaskAware(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, hidden_states, attention_mask=None, output_attentions=False):
        y = self.lin(hidden_states)
        if attention_mask is not None:
            y = y * attention_mask.unsqueeze(-1)
        weights = torch.ones(2, 3, device=y.device) if output_attentions else None
        return SimpleNamespace(output=y, aux_loss=y.square().mean(), attention_weights=weights)


def test_signature_filtering_and_output_aggregation():
    torch.manual_seed(0)
    masked = MaskAware(4)
    stack = Stack([Scale(2.0), masked, Scale(0.5)])
    x = torch.randn(2, 3, 4)
    mask = torch.ones(2, 3)

    out = stack(x, attention_mask=mask, output_attentions=True)

    s0 = x * 2.0
    s1 = masked(hidden_states=s0, attention_mask=mask, output_attentions=True)
    expected = s1.output * 0.5
    assert torch.allclose(out.output, expected)
    assert torch.allclose(out.aux_loss, s1.aux_loss)
    assert len(out.attention_weights) == 1
    assert torch.equal(out.attention_weights[0], torch.ones(2, 3))

    described = stack.describe()
    assert described[0]['accepts'] == ['hidden_states']
    assert 'attention_mask' in described[1]['accepts']
    assert described[0]['hidden_states'] == 'keyword'
    assert described[0]['cache_arg'] is None
    assert all(entry['stateful'] is False for entry in described)


class Bias(nn.Module):
    def forward(self, hidden_states, temperature=1.0):
        return hidden_states * temperature


def test_extra_kwargs_are_forwarded_only_to_accepting_layers():
    x = torch.randn(2, 3, 4)
    stack = Stack([nn.Identity(), Bias()])

    out = stack(x, temperature=2.0)
    assert torch.allclose(out.output, x * 2.0)

    with pytest.raises(TypeError, match='temprature'):
        stack(x, temprature=2.0)


class PosOnly(nn.Module):
    def forward(self, x, /):
        return x + 1.0


class KwOnly(nn.Module):
    def forward(self, *, hidden_states):
        return hidden_states * 3.0


def test_positional_only_and_keyword_only_layers():
    stack = Stack([PosOnly(), KwOnly()])
    out = stack(torch.zeros(2, 2))
    assert torch.allclose(out.output, torch.full((2, 2), 3.0))

    described = stack.describe()
    assert described[0]['hidden_states'] == 'positional'
    assert described[0]['accepts'] == []
    assert described[1]['hidden_states'] == 'keyword'
    assert described[1]['accepts'] == ['hidden_states']


class NeedsScale(nn.Module):
    def forward(self, hidden_states, scale):
        return hidden_states * scale


def test_construction_validation():
    with pytest.raises(TypeError, match='sequence'):
        Stack(nn.Linear(2, 2))
    with pytest.raises(ValueError, match='at least one layer'):
        Stack([])
    with pytest.raises(TypeError, match=r'layer 1.*nn.Module'):
        Stack([nn.Identity(), object()])
    with pytest.raises(TypeError, match='scale'):
        Stack([NeedsScale()])
    with pytest.raises(TypeError, match='final_norm'):
        Stack([nn.Identity()], final_norm=object())


class ReturnsTuple(nn.Module):
    def forward(self, hidden_states):
        return hidden_states, hidden_states


def test_bad_return_is_a_clear_error():
    stack = Stack([nn.Identity(), ReturnsTuple()])
    with pytest.raises(RuntimeError) as excinfo:
        stack(torch.zeros(1, 2))
    message = str(excinfo.value)
    assert 'layer 1' in message
    assert 'ReturnsTuple' in message
    assert isinstance(excinfo.value.__cause__, TypeError)


class Boom(nn.Module):
    def forward(self, hidden_states):
        raise ValueError('boom')


def test_layer_exception_keeps_location_and_cause():
    stack = Stack([nn.Identity(), Boom()])
    with pytest.raises(RuntimeError) as excinfo:
        stack(torch.zeros(1, 2))
    message = str(excinfo.value)
    assert 'layer 1' in message
    assert 'Boom' in message
    assert 'boom' in message
    assert isinstance(excinfo.value.__cause__, ValueError)


@pytest.mark.parametrize(
    'residual,residual_kwargs',
    [('hyper', {'num_streams': 3}), ('attn_res', {'block_size': 1})],
)
def test_stateful_stack_matches_transformer_encoder(residual, residual_kwargs):
    torch.manual_seed(0)
    encoder = TransformerEncoder(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        dropout=0.0,
        attn='mha',
        ffn='swiglu',
        residual=residual,
        residual_kwargs=residual_kwargs,
        final_norm=False,
    ).eval()
    stack = Stack(list(encoder.layers)).eval()
    assert stack.describe()[0]['stateful'] is True

    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        reference = encoder(x, output_attentions=True, output_hidden_states=True)
        out = stack(x, output_attentions=True, output_hidden_states=True)

    assert torch.allclose(out.output, reference.output, atol=1e-6)
    assert len(out.hidden_states) == len(reference.hidden_states) == 3
    for got, expected in zip(out.hidden_states, reference.hidden_states):
        assert torch.allclose(got, expected, atol=1e-6)
    assert out.residual_state is not None


def test_stateful_state_cannot_be_followed_by_stateless_layer():
    hyper = DecoderLayer(
        model_dim=16, num_heads=2, num_kv_heads=1, dropout=0.0,
        residual='hyper', residual_kwargs={'num_streams': 2}, idx=0,
    )
    plain = DecoderLayer(model_dim=16, num_heads=2, num_kv_heads=1, dropout=0.0, idx=1)
    stack = Stack([hyper, plain])
    with pytest.raises(RuntimeError) as excinfo:
        stack(torch.randn(2, 3, 16))
    message = str(excinfo.value)
    assert 'layer 0' in message
    assert 'layer 1' in message
    assert 'residual_state' in message


def test_cache_prefill_matches_token_by_token_decode():
    torch.manual_seed(0)
    layers = [
        DecoderLayer(model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0, idx=i)
        for i in range(2)
    ]
    stack = Stack(layers).eval()
    x = torch.randn(2, 5, 32)

    with torch.no_grad():
        caches = stack.alloc_cache()
        assert isinstance(caches, ModelCache)
        assert len(caches) == 2
        prefill = stack(x, past_key_values=caches)
        assert prefill.past_key_values is caches
        assert len(caches) == 2
        assert all(cache.seq_length == 5 for cache in caches.values())

        decode_caches = stack.alloc_cache()
        outputs = []
        for t in range(x.shape[1]):
            step = stack(x[:, t:t + 1], past_key_values=decode_caches)
            assert step.past_key_values is decode_caches
            outputs.append(step.output)
        decode = torch.cat(outputs, dim=1)

    max_diff = (prefill.output - decode).abs().max().item()
    assert max_diff < 1e-5, f'prefill vs decode max diff = {max_diff:.3e}'


def test_single_layer_cache_alias_and_cache_validation():
    torch.manual_seed(0)
    one = Stack([DecoderLayer(model_dim=16, num_heads=2, num_kv_heads=1, dropout=0.0)]).eval()
    cache = one.alloc_cache()[0]
    x = torch.randn(2, 3, 16)
    out = one(x, past_key_value=cache)
    assert out.output.shape == x.shape
    assert out.past_key_values is not None
    assert out.past_key_values[0] is cache

    with pytest.raises(ValueError, match='not both'):
        one(x, past_key_value=cache, past_key_values=[cache])

    two = Stack([
        DecoderLayer(model_dim=16, num_heads=2, num_kv_heads=1, dropout=0.0, idx=0),
        DecoderLayer(model_dim=16, num_heads=2, num_kv_heads=1, dropout=0.0, idx=1),
    ]).eval()
    with pytest.raises(ValueError, match='one-layer'):
        two(x, past_key_value=cache)
    with pytest.raises(ValueError, match='expected 2, got 1'):
        two(x, past_key_values=[cache])
    bad = ModelCache()
    bad[5] = cache
    with pytest.raises(ValueError, match='integer keys'):
        two(x, past_key_values=bad)


def test_empty_model_cache_is_filled_in_place_by_stack():
    torch.manual_seed(0)
    layers = [
        DecoderLayer(model_dim=16, num_heads=2, num_kv_heads=1, dropout=0.0, idx=i)
        for i in range(2)
    ]
    stack = Stack(layers).eval()
    caches = ModelCache()
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        out = stack(x, past_key_values=caches)
    assert out.past_key_values is caches
    assert len(caches) == 2
    assert caches.seq_length == 4
    assert all(cache.seq_length == 4 for cache in caches.values())


class _StackCausalLM(CausalLanguageModel):
    def __init__(self, vocab_size=32, dim=16, num_layers=2):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.decoder = Stack(
            [
                DecoderLayer(
                    model_dim=dim,
                    num_heads=2,
                    num_kv_heads=1,
                    dropout=0.0,
                    idx=i,
                )
                for i in range(num_layers)
            ],
            final_norm=nn.RMSNorm(dim),
        )
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids, start_pos=0, past_key_values=None, **kwargs):
        x = self.token_emb(input_ids)
        out = self.decoder(x, embedding_start=start_pos, past_key_values=past_key_values)
        return CausalLanguageModelOutput(
            logits=self.head(out.output),
            past_key_values=out.past_key_values,
        )


def test_causal_language_model_generate_uses_stack_model_cache():
    torch.manual_seed(0)
    lm = _StackCausalLM().eval()
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    caches = ModelCache()
    sampler = Sampler(temperature=1e-5, repetition_penalty=1.0)
    with torch.no_grad():
        generated = lm.generate(
            input_ids,
            max_new_tokens=3,
            sampler=sampler,
            past_key_values=caches,
        )

        ref_caches = ModelCache()
        ref_out = lm(input_ids, start_pos=0, past_key_values=ref_caches)
        next_token = ref_out.logits[:, -1:].argmax(dim=-1)
        pieces = [input_ids, next_token]
        for _ in range(2):
            ref_out = lm(
                next_token,
                start_pos=ref_caches.seq_length,
                past_key_values=ref_caches,
            )
            next_token = ref_out.logits[:, -1:].argmax(dim=-1)
            pieces.append(next_token)
        expected = torch.cat(pieces, dim=1)

    assert generated.shape == (2, 8)
    assert torch.equal(generated[:, :5], input_ids)
    assert torch.equal(generated, expected)
    assert caches.seq_length == 7
    assert len(caches) == 2


def test_layer_kwargs_target_one_layer_and_reserve_control_arguments():
    x = torch.randn(2, 3, 4)
    stack = Stack([nn.Identity(), Bias()])
    out = stack(x, layer_kwargs={1: {'temperature': 4.0}})
    assert torch.allclose(out.output, x * 4.0)

    with pytest.raises(ValueError, match='hidden_states'):
        stack(x, layer_kwargs={0: {'hidden_states': x}})
    with pytest.raises(ValueError, match='layer indices'):
        stack(x, layer_kwargs={5: {}})
    with pytest.raises(TypeError, match='layer_kwargs'):
        stack(x, layer_kwargs={1: 'not a dict'})


def test_gradient_checkpointing():
    torch.manual_seed(0)
    layers = [
        DecoderLayer(model_dim=16, num_heads=2, num_kv_heads=1, dropout=0.0, idx=i)
        for i in range(2)
    ]
    stack = Stack(layers, gradient_checkpointing=True)
    assert all(layer.gradient_checkpointing for layer in layers)
    x = torch.randn(2, 4, 16)
    out = stack(x)
    out.output.square().mean().backward()
    assert all(layer.attn.q_proj.weight.grad is not None for layer in layers)


def test_module_protocol_and_state_dict_layout():
    layer0 = nn.Linear(4, 4)
    layer1 = nn.Linear(4, 4)
    norm = nn.LayerNorm(4)
    stack = Stack([layer0, layer1], final_norm=norm)

    assert len(stack) == 2
    assert list(stack) == [layer0, layer1]
    assert stack[0] is layer0
    assert stack[1] is layer1

    keys = set(stack.state_dict().keys())
    assert 'layers.0.weight' in keys
    assert 'layers.1.weight' in keys
    assert 'final_norm.weight' in keys
    assert not any(key.startswith('0.') for key in keys)
