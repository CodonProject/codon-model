'''Tests for stateful residual topologies in DecoderLayerConfig (hyper / attn_res).'''
import json

import pytest
import torch
import torch.nn as nn

from codon.block import (
    AttnResMixer,
    AttnResState,
    AttnResTopology,
    DecoderLayer,
    DecoderLayerConfig,
    EncoderConfig,
    EncoderLayer,
    HyperConnection,
    HyperTopology,
    ResidualTopology,
    StreamResidualState,
    TransformerEncoder,
    build_residual_topology,
    register_residual_topology,
)
from codon.ops.hyper_connections import expand_streams, reduce_streams


def _dims():
    return dict(model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0)


def _x():
    torch.manual_seed(0)
    return torch.randn(2, 6, 32)


# ---------------------------------------------------------------------------
# Topology objects
# ---------------------------------------------------------------------------

def test_hyper_topology_state_roundtrip():
    x = _x()
    topo = HyperTopology(num_streams=3)
    state = topo.init_state(x)
    assert isinstance(state, StreamResidualState)
    assert state.streams.shape == (3, 2, 6, 32)
    assert torch.equal(state.streams, expand_streams(x, 3))
    assert torch.allclose(topo.finalize(state), reduce_streams(state.streams))
    assert topo.begin_layer(state, 0) is state


def test_attn_res_topology_seals_at_block_boundaries():
    x = _x()
    topo = AttnResTopology(block_size=2)
    state = topo.init_state(x)
    assert state.blocks == [] and state.partial_block is x
    s0 = topo.begin_layer(state, 0)
    assert len(s0.blocks) == 1 and s0.partial_block is None
    assert s0.blocks[0] is x
    # inside a block: leave state untouched
    s1 = topo.begin_layer(s0, 1)
    assert s1 is s0
    # next boundary on layer 2 with partial None keeps state as-is
    assert topo.begin_layer(s1, 2) is s1
    s1 = AttnResState(blocks=list(s1.blocks), partial_block=torch.ones_like(x))
    s2 = topo.begin_layer(s1, 2)
    assert len(s2.blocks) == 2 and s2.partial_block is None
    assert torch.equal(s2.blocks[1], torch.ones_like(x))


def test_attn_res_topology_finalize_prefers_partial():
    x = _x()
    topo = AttnResTopology(block_size=2)
    out = topo.finalize(AttnResState(blocks=[x], partial_block=x * 2))
    assert torch.equal(out, x * 2)
    out2 = topo.finalize(AttnResState(blocks=[x, x * 3], partial_block=None))
    assert torch.equal(out2, x * 3)
    with pytest.raises(ValueError):
        topo.finalize(AttnResState(blocks=[], partial_block=None))


def test_build_residual_topology_resolves_aliases():
    for name, cls in [('hyper', HyperTopology), ('hc', HyperTopology),
                      ('attn_res', AttnResTopology), ('attnres', AttnResTopology)]:
        cfg = DecoderLayerConfig(residual=name, residual_kwargs={'num_streams': 2} if 'hyper' in name or name == 'hc' else {'block_size': 2})
        assert isinstance(build_residual_topology(cfg), cls)
    cfg = DecoderLayerConfig(residual='add')
    assert build_residual_topology(cfg) is None


# ---------------------------------------------------------------------------
# Layer construction & forward
# ---------------------------------------------------------------------------

def test_hyper_n1_static_equals_plain_add():
    torch.manual_seed(1)
    plain = DecoderLayer(**_dims(), residual='add')
    hyper = DecoderLayer(**_dims(), residual='hyper',
                         residual_kwargs={'num_streams': 1, 'dynamic': False})
    plain.eval()
    hyper.eval()
    missing, unexpected = hyper.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected
    assert isinstance(hyper.hc_attn, HyperConnection)
    assert isinstance(hyper.hc_ffn, HyperConnection)
    assert hyper.hc_attn.layer_index == 0 and hyper.hc_ffn.layer_index == 1

    x = _x()
    with torch.no_grad():
        ref = plain(x).output
        out = hyper(x)
    assert out.output.shape == x.shape
    assert isinstance(out.residual_state, StreamResidualState)
    assert out.residual_state.streams.shape == (1, 2, 6, 32)
    assert torch.allclose(out.output, ref, atol=1e-6), (out.output - ref).abs().max()


def test_hyper_manual_state_chaining_matches_stack():
    torch.manual_seed(2)
    enc = TransformerEncoder(**_dims(), num_layers=2, attn='mha', ffn='swiglu',
                             residual='hyper', residual_kwargs={'num_streams': 3},
                             final_norm=False)
    enc.eval()
    x = _x()
    with torch.no_grad():
        stack_out = enc(x).output
        state = enc.layers[0](x).residual_state
        assert isinstance(state, StreamResidualState)
        y = enc.layers[1](state)
        manual = reduce_streams(y.residual_state.streams)
    assert torch.allclose(stack_out, manual, atol=1e-6)
    assert y.residual_state.streams.shape == (3, 2, 6, 32)


def test_attn_res_layer_and_stack():
    torch.manual_seed(3)
    enc = TransformerEncoder(**_dims(), num_layers=2, attn='mha', ffn='swiglu',
                             residual='attn_res', residual_kwargs={'block_size': 1},
                             final_norm=False)
    enc.eval()
    x = _x()
    with torch.no_grad():
        out = enc(x)
        state0 = enc.layers[0](x).residual_state
        assert isinstance(state0, AttnResState)
        assert len(state0.blocks) == 1 and state0.partial_block is not None
        state1 = enc.layers[1](state0).residual_state
        assert len(state1.blocks) == 2 and len(state1.partial_block.shape) == 3
    assert out.output.shape == x.shape
    assert torch.allclose(out.output, state1.partial_block, atol=1e-6)


def test_attn_res_uses_two_mixers_per_layer():
    layer = DecoderLayer(**_dims(), residual='attn_res')
    assert isinstance(layer.attn_res_attn, AttnResMixer)
    assert isinstance(layer.attn_res_ffn, AttnResMixer)
    params = {id(p) for p in layer.parameters()}
    for p in list(layer.attn_res_attn.parameters()) + list(layer.attn_res_ffn.parameters()):
        assert id(p) in params


def test_hyper_encoder_config_forward():
    cfg = EncoderConfig(**_dims(), num_layers=2, residual='hyper',
                        residual_kwargs={'num_streams': 2, 'dynamic': True})
    enc = TransformerEncoder(config=cfg)
    enc.eval()
    x = _x()
    with torch.no_grad():
        out = enc(x)
    assert out.output.shape == x.shape
    # layer indices advance 0,1 -> hc_attn 0,2; hc_ffn 1,3
    assert enc.layers[0].hc_attn.layer_index == 0
    assert enc.layers[0].hc_ffn.layer_index == 1
    assert enc.layers[1].hc_attn.layer_index == 2
    assert enc.layers[1].hc_ffn.layer_index == 3


def test_dense_and_moe_accept_residual_kwargs():
    from codon.block import TransformerDenseDecoder, TransformerMoEDecoder
    dense = TransformerDenseDecoder(**_dims(), residual='hyper',
                                    residual_kwargs={'num_streams': 2})
    out = dense(_x())
    assert out.output.shape == (2, 6, 32)
    assert isinstance(out.residual_state, StreamResidualState)
    moe = TransformerMoEDecoder(**_dims(), num_experts=2, top_k=1,
                                residual='hyper', residual_kwargs={'num_streams': 2})
    out_m = moe(_x())
    assert out_m.output.shape == (2, 6, 32)
    assert isinstance(out_m.residual_state, StreamResidualState)


# ---------------------------------------------------------------------------
# Validation & unsupported paths
# ---------------------------------------------------------------------------

def test_stateful_requires_pre_norm():
    with pytest.raises(ValueError):
        DecoderLayerConfig(**_dims(), norm='post', residual='hyper')
    with pytest.raises(ValueError):
        DecoderLayerConfig(**_dims(), norm='post', residual='attn_res')


def test_residual_kwargs_validation():
    with pytest.raises(ValueError):
        DecoderLayer(**_dims(), residual='hyper', residual_kwargs={'unknown': 1})
    with pytest.raises(ValueError):
        DecoderLayer(**_dims(), residual='attn_res', residual_kwargs={'num_streams': 2})


def test_stateful_rejects_kv_cache_grad_checkpoint_and_forward_dc():
    layer = DecoderLayer(**_dims(), residual='hyper', residual_kwargs={'num_streams': 2})
    x = _x()
    with pytest.raises(NotImplementedError):
        layer(x, past_key_value=object())
    layer.gradient_checkpointing = True
    with pytest.raises(RuntimeError):
        layer(x)  # grad enabled in train mode
    layer.gradient_checkpointing = False
    out = layer(x)
    with pytest.raises(NotImplementedError):
        layer.forward_dc(out)


def test_stateful_rejects_wrong_state_type():
    hyper = DecoderLayer(**_dims(), residual='hyper', residual_kwargs={'num_streams': 2})
    attn_res = DecoderLayer(**_dims(), residual='attn_res')
    wrong = AttnResState(blocks=[], partial_block=_x())
    with pytest.raises(TypeError):
        hyper(wrong)
    with pytest.raises(TypeError):
        attn_res(StreamResidualState(streams=expand_streams(_x(), 2)))


def test_residual_counter_plugin_registration():
    from codon.block.transformer.builders import (
        register_residual_topology, build_residual_topology, is_residual_topology,
    )

    class _ScaleTopology(ResidualTopology):
        kind = 'scale'
        def __init__(self, factor):
            self.factor = factor
        def init_state(self, hidden_states):
            return hidden_states * self.factor
        def begin_layer(self, state, layer_index=0):
            return state
        def finalize(self, state):
            return state

    register_residual_topology('test_scale', lambda cfg: _ScaleTopology(cfg.residual_kwargs.get('factor', 1.0)))
    assert is_residual_topology('test_scale')
    cfg = DecoderLayerConfig(residual='test_scale', residual_kwargs={'factor': 2.0})
    topo = build_residual_topology(cfg)
    assert topo.factor == 2.0
    with pytest.raises(NotImplementedError):
        DecoderLayer(**_dims(), residual='test_scale', residual_kwargs={'factor': 2.0})(_x())


def test_config_json_roundtrip_preserves_residual_kwargs():
    cfg = DecoderLayerConfig(**_dims(), residual='attn_res', residual_kwargs={'block_size': 2})
    data = json.loads(json.dumps(cfg.to_dict()))
    assert data['residual'] == 'attn_res'
    assert data['residual_kwargs'] == {'block_size': 2}
    restored = DecoderLayerConfig.from_dict(data)
    assert restored.residual == 'attn_res'
    assert dict(restored.residual_kwargs) == {'block_size': 2}
