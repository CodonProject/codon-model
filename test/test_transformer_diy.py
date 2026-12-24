'''Tests for the DIY Transformer decoder layer (configs, registries, hooks, legacy compat).'''
import json

import pytest
import torch
import torch.nn as nn

from codon.block.transformer import DecoderLayerConfig
from codon.block import (
    DecoderLayer,
    MultiHeadAttention,
    TransformerDenseDecoder,
    TransformerMoEDecoder,
    DecoderLayer,
    build_attention,
    build_ffn,
    build_norm,
    build_residual,
    register_attention,
    register_ffn,
    register_norm,
    register_residual,
)
from codon.block.mlp import MLP
from codon.block.moe import MoE, ParallelMoE
from codon.block.transformer import FlowOutput, TransformerDecoderOutput
from codon.model.cache import build_cache


# ---------------------------------------------------------------------------
# Custom building blocks registered once for the tests below.
# ---------------------------------------------------------------------------

class _LinearFFN(nn.Module):
    def __init__(self, dim: int, scale: float = 1.0):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.scale = scale

    def forward(self, x):
        return self.proj(x) * self.scale


@register_ffn('diy_linear_ffn')
def _make_diy_ffn(config):
    return _LinearFFN(config.model_dim, **config.ffn_kwargs)


@register_attention('diy_tagged_mha')
def _make_diy_attn(config):
    return MultiHeadAttention(
        hidden_size=config.model_dim,
        num_heads=config.num_heads,
        num_kv_heads=config.num_kv_heads,
        dropout=0.0,
        is_causal=True,
        **config.attn_kwargs,
    )


@register_norm('diy_ln')
def _make_diy_norm(dim):
    return nn.LayerNorm(dim)


@register_residual('diy_half')
def _make_diy_residual(config):
    def _fn(residual, update, scale=1.0):
        return residual + 0.5 * scale * update
    return _fn


def _tiny(model_dim=32, num_heads=4, num_kv_heads=2):
    return dict(model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads, dropout=0.0)


def _eval_layer(layer):
    layer.eval()
    return layer


# ---------------------------------------------------------------------------
# Legacy compatibility: state_dict keys, manual forward equations, configs.
# ---------------------------------------------------------------------------

def test_legacy_dense_state_dict_keys_unchanged():
    kw = _tiny()
    plain = TransformerDenseDecoder(mlp_ratio=2.0, idx='a', **kw)
    assert list(plain.state_dict().keys()) == [
        'attn_norm.gamma',
        'attn.q_proj.weight', 'attn.k_proj.weight', 'attn.v_proj.weight',
        'attn.q_norm.weight', 'attn.k_norm.weight', 'attn.o_proj.weight',
        'fn_norm.gamma',
        'mlp.fc1.weight', 'mlp.fc2.weight',
    ]
    gated = TransformerDenseDecoder(mlp_ratio=2.0, use_mlp_gate=True, idx='b', **kw)
    assert [k for k in gated.state_dict() if k.startswith('mlp.')] == [
        'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight',
    ]
    swiglu = TransformerDenseDecoder(use_swiglu=True, idx='c', **kw)
    assert [k for k in swiglu.state_dict() if k.startswith('mlp.')] == [
        'mlp.gate_up_proj.weight', 'mlp.down_proj.weight',
    ]
    assert swiglu.mlp.hidden_features == (int(32 * 8 / 3) + 127) // 128 * 128
    assert not hasattr(swiglu.mlp.gate_up_proj, 'bias') or swiglu.mlp.gate_up_proj.bias is None


def test_legacy_moe_state_dict_keys_unchanged():
    kw = _tiny()
    moe = TransformerMoEDecoder(top_k=2, num_experts=2, mlp_ratio=2.0, idx='m', **kw)
    assert list(moe.state_dict().keys()) == [
        'attn_norm.gamma',
        'attn.q_proj.weight', 'attn.k_proj.weight', 'attn.v_proj.weight',
        'attn.q_norm.weight', 'attn.k_norm.weight', 'attn.o_proj.weight',
        'fn_norm.gamma',
        'moe.experts.0.fc1.weight', 'moe.experts.0.fc1.bias',
        'moe.experts.0.fc2.weight', 'moe.experts.0.fc2.bias',
        'moe.experts.1.fc1.weight', 'moe.experts.1.fc1.bias',
        'moe.experts.1.fc2.weight', 'moe.experts.1.fc2.bias',
        'moe.gate.weight',
    ]
    # Legacy defaults: hidden = 4*D, expert bias present, expert dropout 0.1.
    legacy = TransformerMoEDecoder(top_k=2, num_experts=2, **kw)
    assert legacy.moe.hidden_features == 4 * 32
    assert legacy.moe.experts[0].fc1.bias is not None
    assert legacy.moe.experts[0].dropout.p == pytest.approx(0.1)
    # New optional knobs.
    tuned = TransformerMoEDecoder(
        top_k=2, num_experts=2, use_swiglu=True, mlp_bias=False, mlp_dropout=0.0, **kw
    )
    assert tuned.moe.use_swiglu is True
    assert [k for k in tuned.state_dict() if k.startswith('moe.experts.0.')] == [
        'moe.experts.0.gate_up_proj.weight', 'moe.experts.0.down_proj.weight',
    ]


@pytest.mark.parametrize('kind', ['plain', 'gated', 'swiglu'])
def test_dense_legacy_forward_matches_manual_equation(kind):
    torch.manual_seed(0)
    kw = _tiny()
    layer_kwargs = dict(model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0, idx='x')
    if kind == 'plain':
        layer = TransformerDenseDecoder(mlp_ratio=2.0, **layer_kwargs)
    elif kind == 'gated':
        layer = TransformerDenseDecoder(mlp_ratio=2.0, use_mlp_gate=True, **layer_kwargs)
    else:
        layer = TransformerDenseDecoder(use_swiglu=True, **layer_kwargs)
    _eval_layer(layer)
    x = torch.randn(2, 5, 32)
    out = layer(x)

    h = layer.attn_norm(x)
    ao = layer.attn(hidden_states=h)
    h = x + layer.dropout(ao.output)
    expected = h + layer.mlp(layer.fn_norm(h))
    assert isinstance(out, TransformerDecoderOutput)
    assert out.idx == 'x'
    torch.testing.assert_close(out.output, expected)
    assert out.past_key_value is None
    # flow() still returns a FlowOutput.
    fo = layer.flow(layer.fn_norm(h))
    assert isinstance(fo, FlowOutput) and fo.aux_loss is None


def test_moe_legacy_forward_matches_manual_equation():
    torch.manual_seed(0)
    layer = TransformerMoEDecoder(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        top_k=2, num_experts=4, idx='m',
    )
    _eval_layer(layer)
    x = torch.randn(2, 5, 32)
    out = layer(x)
    h = layer.attn_norm(x)
    ao = layer.attn(hidden_states=h)
    h = x + layer.dropout(ao.output)
    mo = layer.moe(layer.fn_norm(h))
    expected = h + mo.output
    torch.testing.assert_close(out.output, expected)
    assert out.aux_loss is mo.aux_loss


def test_config_built_layer_matches_legacy_dense():
    torch.manual_seed(0)
    legacy = TransformerDenseDecoder(
        model_dim=32, num_heads=4, num_kv_heads=2, mlp_ratio=2.0,
        use_mlp_gate=True, use_qk_norm=True, use_attn_gate=False, dropout=0.0,
        attn_type='multihead', attn_bias=False, mlp_bias=True, idx=7,
    )
    cfg = DecoderLayerConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='multihead',
        attn_kwargs={
            'use_qk_norm': True, 'use_gate': False, 'dropout': 0.0,
            'is_causal': True, 'bias': False, 'fuse_qkv': False, 'use_triton': False,
        },
        ffn='mlp', ffn_kwargs={'mlp_ratio': 2.0, 'use_gate': True, 'bias': True, 'dropout': 0.0},
        idx=7,
    )
    from_cfg = DecoderLayer(config=cfg)
    assert list(from_cfg.state_dict().keys()) == list(legacy.state_dict().keys())
    from_cfg.load_state_dict(legacy.state_dict(), strict=True)
    _eval_layer(legacy)
    _eval_layer(from_cfg)
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(from_cfg(x).output, legacy(x).output)
    assert from_cfg.idx == legacy.idx == '7'


# ---------------------------------------------------------------------------
# DIY building blocks: custom attention / FFN / norm / residual.
# ---------------------------------------------------------------------------

def test_custom_blocks_are_used_and_trainable():
    torch.manual_seed(0)
    cfg = DecoderLayerConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='diy_tagged_mha', attn_kwargs={'bias': True},
        ffn='diy_linear_ffn', ffn_kwargs={'scale': 0.5},
        norm='pre', norm_type='diy_ln', residual='diy_half', residual_scale=2.0,
        attn_dropout=True, ffn_dropout=False, idx='diy',
    )
    layer = DecoderLayer(config=cfg)
    assert isinstance(layer.attn, MultiHeadAttention)
    assert layer.attn.q_proj.bias is not None
    assert isinstance(layer.mlp, _LinearFFN)
    assert isinstance(layer.attn_norm, nn.LayerNorm)
    assert isinstance(layer.fn_norm, nn.LayerNorm)
    assert layer._ffn_attr == 'mlp'

    layer.eval()
    x = torch.randn(2, 4, 32)
    out = layer(x)
    # diy_half residual: residual + 0.5 * scale * update, applied per sublayer.
    a = layer.attn(layer.attn_norm(x)).output
    h = x + 0.5 * 2.0 * a
    f = layer.mlp(layer.fn_norm(h))
    expected = h + 0.5 * 2.0 * f
    torch.testing.assert_close(out.output, expected)
    assert list(layer.state_dict().keys()) == [
        'attn_norm.weight', 'attn_norm.bias',
        'attn.q_proj.weight', 'attn.q_proj.bias',
        'attn.k_proj.weight', 'attn.k_proj.bias',
        'attn.v_proj.weight', 'attn.v_proj.bias',
        'attn.q_norm.weight', 'attn.k_norm.weight',
        'attn.o_proj.weight', 'attn.o_proj.bias',
        'fn_norm.weight', 'fn_norm.bias',
        'mlp.proj.weight', 'mlp.proj.bias',
    ]

    layer.train()
    out = layer(x)
    (out.output.sum() + (out.aux_loss if out.aux_loss is not None else 0)).backward()
    assert layer.mlp.proj.weight.grad is not None
    assert layer.attn.q_proj.weight.grad is not None


def test_register_helpers_accept_decorator_and_direct_forms():
    def attn_factory(config):
        return MultiHeadAttention(
            hidden_size=config.model_dim, num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads, dropout=0.0, is_causal=True,
        )

    register_attention('diy_second_mha', attn_factory)
    register_ffn('diy_second_ffn')(lambda config: _LinearFFN(config.model_dim))
    register_norm('diy_second_norm', lambda dim: nn.LayerNorm(dim))
    register_residual('diy_second_res', lambda config: lambda r, u, s=1.0: r + s * u)

    cfg = DecoderLayerConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='diy_second_mha', ffn='diy_second_ffn',
        norm_type='diy_second_norm', residual='diy_second_res',
    )
    layer = _eval_layer(DecoderLayer(config=cfg))
    out = layer(torch.randn(1, 3, 32))
    assert out.output.shape == (1, 3, 32)
    assert isinstance(layer.mlp, _LinearFFN)
    assert isinstance(build_norm('diy_second_norm', 32), nn.LayerNorm)
    assert callable(build_residual('diy_second_res', cfg))
    assert callable(build_attention(cfg))
    assert callable(build_ffn(cfg))


def test_custom_attention_works_with_kv_cache():
    torch.manual_seed(0)
    cfg = DecoderLayerConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='diy_tagged_mha', ffn='diy_linear_ffn',
    )
    layer = _eval_layer(DecoderLayer(config=cfg))
    cache = build_cache(layer.attn)
    prefill = layer(torch.randn(1, 4, 32), past_key_value=cache)
    assert prefill.output.shape == (1, 4, 32)
    step = layer(torch.randn(1, 1, 32), past_key_value=cache)
    assert step.output.shape == (1, 1, 32)
    assert step.past_key_value is cache


def test_builtin_attention_registry_covers_all_blocks():
    from codon.block.attention import (
        BasicLinearAttention,
        GatedDeltaAttention,
        KimiDeltaAttention,
        MultiHeadAttentionKEV,
        MultiHeadAttentionLegacy,
    )
    from codon.block.fourier import MultiHeadFourier

    cases = {
        'mha': MultiHeadAttention,
        'multihead': MultiHeadAttention,
        'fourier': MultiHeadFourier,
        'mhf': MultiHeadFourier,
        'linear': BasicLinearAttention,
        'basic_linear': BasicLinearAttention,
        'gdn': GatedDeltaAttention,
        'gated_delta': GatedDeltaAttention,
        'kda': KimiDeltaAttention,
        'kimi_delta': KimiDeltaAttention,
        'legacy': MultiHeadAttentionLegacy,
        'mha_legacy': MultiHeadAttentionLegacy,
        'kev': MultiHeadAttentionKEV,
        'mha_kev': MultiHeadAttentionKEV,
    }
    for name, cls in cases.items():
        cfg = DecoderLayerConfig(
            model_dim=64, num_heads=4, num_kv_heads=2, dropout=0.0, attn=name,
        )
        module = build_attention(cfg)
        assert isinstance(module, cls), name


@pytest.mark.parametrize('attn_name', ['linear', 'gdn', 'kda', 'legacy', 'kev'])
def test_config_attention_blocks_forward(attn_name):
    torch.manual_seed(0)
    layer = DecoderLayer(
        model_dim=64, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn=attn_name, ffn='swiglu',
        ffn_kwargs={'hidden_features': 64, 'dropout': 0.0},
    )
    layer.eval()
    x = torch.randn(2, 5, 64)
    out = layer(x)
    assert out.output.shape == (2, 5, 64)
    assert torch.isfinite(out.output).all()


def test_legacy_attention_block_supports_mla_kwargs():
    from codon.block.attention import MultiHeadAttentionLegacy
    cfg = DecoderLayerConfig(
        model_dim=64, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='legacy',
        attn_kwargs={'q_lora_rank': 16, 'kv_lora_rank': 16, 'rope_dim': 8},
    )
    module = build_attention(cfg)
    assert isinstance(module, MultiHeadAttentionLegacy)
    assert module.use_mla is True
    layer = _eval_layer(DecoderLayer(config=cfg))
    out = layer(torch.randn(1, 4, 64))
    assert out.output.shape == (1, 4, 64)


# ---------------------------------------------------------------------------
# Topology: pre/post norm, parallel residual, scales, dropouts.
# ---------------------------------------------------------------------------

def _topology_layer(**overrides):
    cfg_kwargs = dict(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='mha', attn_kwargs={'dropout': 0.0},
        ffn='mlp', ffn_kwargs={'mlp_ratio': 2.0, 'dropout': 0.0},
    )
    cfg_kwargs.update(overrides)
    layer = DecoderLayer(config=DecoderLayerConfig(**cfg_kwargs))
    return _eval_layer(layer)


def test_post_norm_forward():
    torch.manual_seed(0)
    layer = _topology_layer(norm='post')
    x = torch.randn(2, 4, 32)
    out = layer(x)
    a = layer.attn(x).output
    h = x + a
    h = layer.attn_norm(h)
    f = layer.mlp(h)
    h = h + f
    expected = layer.fn_norm(h)
    torch.testing.assert_close(out.output, expected)
    assert layer.norm_mode == 'post'


def test_parallel_residual_forward():
    torch.manual_seed(0)
    layer = _topology_layer(residual='parallel')
    x = torch.randn(2, 4, 32)
    out = layer(x)
    attn_in = layer.attn_norm(x)
    fn_in = layer.fn_norm(x)
    a = layer.attn(attn_in).output
    f = layer.mlp(fn_in)
    expected = x + a + f
    torch.testing.assert_close(out.output, expected)
    assert layer.residual_mode == 'parallel'
    # Both branches read the same raw input, not a chained one.
    torch.testing.assert_close(attn_in, layer.attn_norm(x))
    torch.testing.assert_close(fn_in, layer.fn_norm(x))


def test_parallel_residual_scale():
    torch.manual_seed(0)
    layer = _topology_layer(residual='parallel', residual_scale=0.25)
    x = torch.randn(2, 4, 32)
    out = layer(x)
    a = layer.attn(layer.attn_norm(x)).output
    f = layer.mlp(layer.fn_norm(x))
    expected = x + 0.25 * (a + f)
    torch.testing.assert_close(out.output, expected)


def test_pre_and_post_norm_raise_on_invalid_combinations():
    with pytest.raises(ValueError, match='norm placement'):
        DecoderLayerConfig(norm='sideways')
    with pytest.raises(ValueError, match='parallel'):
        DecoderLayerConfig(norm='post', residual='parallel')


def test_attn_and_ffn_output_dropout_flags():
    torch.manual_seed(0)
    layer = _topology_layer(dropout=0.5, attn_dropout=False, ffn_dropout=False)
    x = torch.randn(2, 4, 32)
    layer.eval()
    eval_out = layer(x).output
    layer.train()
    # MHA internal dropout and MLP dropout are both 0.0, only the layer's output
    # dropouts exist and they are disabled -> identical to eval.
    torch.testing.assert_close(layer(x).output, eval_out)

    torch.manual_seed(0)
    layer_attn = _topology_layer(dropout=0.5, attn_dropout=True, ffn_dropout=False)
    layer_attn.train()
    assert not torch.allclose(layer_attn(x).output, layer_attn.eval()(x).output)

    torch.manual_seed(0)
    layer_ffn = _topology_layer(dropout=0.5, attn_dropout=False, ffn_dropout=True)
    layer_ffn.train()
    assert not torch.allclose(layer_ffn(x).output, layer_ffn.eval()(x).output)


# ---------------------------------------------------------------------------
# Serialization.
# ---------------------------------------------------------------------------

def test_config_serialization_roundtrip():
    cfg = DecoderLayerConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='mha', attn_kwargs={'bias': True, 'dropout': 0.0},
        ffn='swiglu', ffn_kwargs={'dropout': 0.0, 'bias': True},
        norm='post', norm_type='rmsnorm', residual='add',
        residual_scale=0.75, attn_dropout=False, ffn_dropout=False, idx=3,
    )
    data = json.loads(json.dumps(cfg.to_dict()))
    restored = DecoderLayerConfig.from_dict(data)
    assert restored == cfg

    torch.manual_seed(0)
    layer = _eval_layer(DecoderLayer(config=cfg))
    restored_layer = _eval_layer(DecoderLayer(config=restored))
    assert list(layer.state_dict().keys()) == list(restored_layer.state_dict().keys())
    restored_layer.load_state_dict(layer.state_dict(), strict=True)
    x = torch.randn(2, 4, 32)
    torch.testing.assert_close(layer(x).output, restored_layer(x).output)


def test_flat_config_and_concise_keywords():
    cfg = DecoderLayerConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='MHA', attn_kwargs={'bias': True},
        ffn='MLP', ffn_kwargs={'mlp_ratio': 2.0},
    )
    assert cfg.attn == 'mha' and cfg.ffn == 'mlp'
    assert cfg.to_dict()['attn_kwargs'] == {'bias': True}
    assert cfg.to_dict()['ffn_kwargs'] == {'mlp_ratio': 2.0}

    torch.manual_seed(0)
    layer = _eval_layer(DecoderLayer(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='mha', attn_kwargs={'bias': True},
        ffn='swiglu', ffn_kwargs={'hidden_features': 64, 'dropout': 0.0},
        norm='pre',
    ))
    assert layer.attn.q_proj.bias is not None
    assert isinstance(layer.mlp, MLP) and layer.mlp.hidden_features == 64
    out = layer(torch.randn(1, 3, 32))
    assert out.output.shape == (1, 3, 32)


# ---------------------------------------------------------------------------
# Direct base-class usage, MoE specifics, misc.
# ---------------------------------------------------------------------------

def test_base_decoder_with_config_moe_ffn():
    torch.manual_seed(0)
    cfg = DecoderLayerConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='mha', attn_kwargs={'dropout': 0.0},
        ffn='moe', ffn_kwargs={
            'top_k': 2, 'num_experts': 4, 'use_aux_loss': True,
            'mlp_ratio': 2.0, 'bias': False, 'dropout': 0.0,
        },
        idx='base_moe',
    )
    layer = DecoderLayer(config=cfg)
    assert hasattr(layer, 'moe') and not hasattr(layer, 'mlp')
    assert layer._ffn_attr == 'moe'
    assert layer.moe.hidden_features == 64
    layer.train()
    x = torch.randn(2, 4, 32)
    out = layer(x)
    assert out.output.shape == (2, 4, 32)
    assert out.aux_loss is not None and out.aux_loss.requires_grad
    (out.output.sum() + out.aux_loss).backward()
    assert layer.moe.gate.weight.grad is not None


def test_moe_swiglu_experts_and_parallel_moe_guard():
    torch.manual_seed(0)
    moe = MoE(model_dim=32, top_k=1, num_experts=2, use_swiglu=True, dropout=0.0)
    moe.train()
    moe.experts  # exists
    assert hasattr(moe.experts[0], 'gate_up_proj')
    x = torch.randn(6, 32)
    out = moe(x)
    assert out.output.shape == (6, 32)
    out.output.sum().backward()
    assert moe.experts[0].gate_up_proj.weight.grad is not None
    with pytest.raises(NotImplementedError, match='use_swiglu'):
        ParallelMoE.from_moe(moe)


def test_mlp_dropout_applies_to_gated_and_swiglu():
    torch.manual_seed(0)
    x = torch.randn(4, 16)
    # dropout=0.0 keeps the exact formulas.
    gated = MLP(16, 24, out_features=16, bias=False, use_gate=True, dropout=0.0)
    gated.eval()
    torch.testing.assert_close(
        gated(x),
        gated.down_proj(torch.nn.functional.silu(gated.gate_proj(x)) * gated.up_proj(x)),
    )
    swiglu = MLP(16, 24, out_features=16, bias=False, use_gate=True, dropout=0.0, act_layer='swiglu')
    swiglu.eval()
    torch.testing.assert_close(
        swiglu(x),
        swiglu.down_proj(swiglu.act(swiglu.gate_up_proj(x))),
    )
    # dropout=1.0 in training zeroes the activation (bias=False -> zero output).
    for act_layer in ('silu', 'swiglu'):
        mlp = MLP(16, 24, out_features=16, bias=False, use_gate=True, dropout=1.0, act_layer=act_layer)
        mlp.train()
        y = mlp(x)
        assert torch.count_nonzero(y) == 0
    mlp = MLP(16, 24, out_features=16, bias=True, use_gate=True, dropout=1.0, act_layer='swiglu')
    mlp.train()
    y = mlp(x)
    torch.testing.assert_close(y, mlp.down_proj.bias.expand_as(y))


def test_unknown_building_blocks_raise_informative_value_error():
    kw = _tiny()
    with pytest.raises(ValueError, match='Unsupported attn_type'):
        TransformerDenseDecoder(attn_type='not_a_real_attn', **kw)
    with pytest.raises(ValueError, match='Unsupported ffn kind'):
        DecoderLayer(config=DecoderLayerConfig(
            model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
            ffn='not_a_real_ffn',
        ))
    with pytest.raises(ValueError, match='Unsupported norm_type'):
        DecoderLayer(config=DecoderLayerConfig(
            model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
            norm_type='not_a_real_norm',
        ))
    with pytest.raises(ValueError, match='Unsupported residual'):
        DecoderLayer(config=DecoderLayerConfig(
            model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0,
            residual='not_a_real_residual',
        ))


def test_gradient_checkpointing_still_works():
    torch.manual_seed(0)
    layer = TransformerDenseDecoder(
        model_dim=32, num_heads=4, num_kv_heads=2, mlp_ratio=2.0, dropout=0.0, idx='gc',
    )
    layer.gradient_checkpointing = True
    layer.train()
    x = torch.randn(2, 4, 32, requires_grad=True)
    out = layer(x)
    out.output.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_legacy_flow_override_still_supported():
    class CustomFlowDecoder(DecoderLayer):
        def __init__(self):
            super().__init__(model_dim=32, num_heads=4, num_kv_heads=2, dropout=0.0)
            self.mlp = nn.Linear(32, 32)

        def flow(self, x):
            return FlowOutput(output=self.mlp(x), aux_loss=None)

    layer = _eval_layer(CustomFlowDecoder())
    x = torch.randn(2, 3, 32)
    out = layer(x)
    a = layer.attn(layer.attn_norm(x)).output
    h = x + a
    torch.testing.assert_close(out.output, h + layer.mlp(layer.fn_norm(h)))


def test_decoder_layer_module_instance_usage():
    # Hand over ready-made modules: geometry is inferred, zero strings/config needed.
    attn = MultiHeadAttention(hidden_size=32, num_heads=4, num_kv_heads=2, dropout=0.0)
    ffn = MLP.SwiGLU(32, hidden_features=64)
    layer = _eval_layer(DecoderLayer(attn=attn, ffn=ffn))
    assert layer.model_dim == 32 and layer.num_heads == 4 and layer.num_kv_heads == 2
    assert layer.attn is attn and layer.mlp is ffn
    assert layer(torch.randn(1, 3, 32)).output.shape == (1, 3, 32)

    # Pure string usage: defaults give a working pre-norm MHA + SwiGLU layer.
    tiny = _eval_layer(DecoderLayer(model_dim=32, num_heads=4))
    assert isinstance(tiny.attn, MultiHeadAttention) and isinstance(tiny.mlp, MLP)
    assert tiny(torch.randn(2, 3, 32)).output.shape == (2, 3, 32)

    # Dense / MoE subclasses accept module overrides too.
    dense = _eval_layer(TransformerDenseDecoder(
        attn=MultiHeadAttention(32, 4), ffn=MLP(32, 64),
    ))
    assert dense.attn.hidden_size == 32 and dense.mlp.hidden_features == 64
    assert dense(torch.randn(2, 3, 32)).output.shape == (2, 3, 32)

    moe_ffn = MoE(model_dim=32, top_k=1, num_experts=2, dropout=0.0)
    moe_layer = _eval_layer(TransformerMoEDecoder(
        attn=MultiHeadAttention(32, 4), ffn=moe_ffn,
    ))
    assert moe_layer.moe is moe_ffn and moe_layer.attn.hidden_size == 32
    assert moe_layer(torch.randn(2, 3, 32)).output.shape == (2, 3, 32)
