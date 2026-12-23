'''Tests for the @configclass migration of encoder, engram, optimizers, pipeline fields and plan.'''
import torch
import pytest

from codon.config import configclass, field
from codon.block.transformer import EncoderConfig, DecoderLayerConfig
from codon.block.transformer.encoder import EncoderLayer, TransformerEncoder
from codon.block.engram import EngramConfig
from codon.optim import (
    AdamWConfig, MuonConfig, RowSparseAdamConfig, ZeroRedundancyConfig,
    JointMuonAdamWConfig,
)
from codon.optim.joint import JointOptimizer
from codon.pipeline.config import (
    OptimizerMixin, CompileMixin, CheckpointMixin, RLCompileMixin,
)
from codon.pipeline.pretrain import PretrainConfig
from codon.pipeline.sft import SFTConfig
from codon.pipeline.rl.dpo import DPOConfig
from codon.pipeline.rl.grpo import GRPOConfig
from codon.utils.plan import (
    Stage, TrainingPlan, ContextTrainingParams, TrainingStepsConfig,
    calculate_training_schedule,
)


def test_transformer_configs_live_in_block_and_keep_lazy_reexports():
    from codon.block.transformer import config as transformer_config
    from codon.config import (
        DecoderLayerConfig as LazyDecoderLayerConfig,
        EncoderConfig as LazyEncoderConfig,
    )
    assert transformer_config.__name__ == 'codon.block.transformer.config'
    assert LazyDecoderLayerConfig is transformer_config.DecoderLayerConfig
    assert LazyEncoderConfig is transformer_config.EncoderConfig
    assert LazyDecoderLayerConfig is DecoderLayerConfig
    assert LazyEncoderConfig is EncoderConfig


def test_encoder_config_roundtrip_and_bidirectional_forward():
    cfg = EncoderConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, num_layers=2,
        dropout=0.0, attn_kwargs={'bias': True},
    )
    assert cfg.num_layers == 2
    assert cfg.is_causal is False

    enc = TransformerEncoder(config=cfg)
    assert len(enc.layers) == 2
    assert all(layer.attn.is_causal is False for layer in enc.layers)

    data = cfg.to_dict()
    assert data['num_layers'] == 2
    assert isinstance(data['attn_kwargs'], dict)
    cfg2 = EncoderConfig(**data)
    assert cfg2.num_layers == 2
    assert cfg2.attn_kwargs['bias'] is True

    # Bidirectional: changing token 0 must influence the output at position 4.
    torch.manual_seed(0)
    x = torch.randn(2, 5, 32)
    x2 = x.clone()
    x2[:, 0] += 1.0
    with torch.no_grad():
        out1 = enc(x)
        out2 = enc(x2)
    assert out1.output.shape == (2, 5, 32)
    assert not torch.allclose(out1.output[:, -1], out2.output[:, -1], atol=1e-5)


def test_encoder_layer_causal_override():
    cfg = EncoderConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, num_layers=1, dropout=0.0,
    )
    layer = EncoderLayer(config=cfg, is_causal=True)
    assert layer.attn.is_causal is True

    # Explicit attention kwargs win over the layer default.
    cfg_causal = EncoderConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, num_layers=1, dropout=0.0,
        attn_kwargs={'is_causal': True},
    )
    enc = TransformerEncoder(config=cfg_causal)
    assert enc.layers[0].attn.is_causal is True


def test_encoder_config_requires_layers_or_num_layers():
    with pytest.raises(ValueError):
        EncoderConfig(
            model_dim=32, num_heads=4, num_kv_heads=2, num_layers=0,
        )
    cfg = EncoderConfig(
        model_dim=32, num_heads=4, num_kv_heads=2, num_layers=1, dropout=0.0,
    )
    layer = EncoderLayer(config=cfg)
    with pytest.raises(ValueError):
        TransformerEncoder(config=cfg, layers=[layer])


def test_engram_config_roundtrip_and_required():
    cfg = EngramConfig(vocab_size=64, hidden_size=16)
    assert cfg.ngram_orders == (2, 3)
    assert cfg.d_mem == len(cfg.ngram_orders) * cfg.num_heads * cfg.head_dim

    data = cfg.to_dict()
    cfg2 = EngramConfig(**data)
    assert cfg2.to_dict() == data

    with pytest.raises(ValueError):
        EngramConfig()
    with pytest.raises(ValueError):
        EngramConfig(vocab_size=64, hidden_size=16, index_dtype='int16')


def test_optimizer_configs_roundtrip():
    configs = [AdamWConfig(), MuonConfig(), RowSparseAdamConfig(),
               ZeroRedundancyConfig(), JointMuonAdamWConfig()]
    for cfg in configs:
        data = cfg.to_dict()
        cfg2 = type(cfg)(**data)
        assert cfg2.to_dict() == data

    assert AdamWConfig().to_kwargs() == {
        'lr': 3e-4, 'betas': (0.9, 0.95), 'eps': 1e-8,
        'weight_decay': 0.1, 'fused': None,
    }
    assert MuonConfig().to_kwargs() == {
        'lr': 1e-3, 'momentum': 0.95, 'nesterov': True,
        'ns_steps': 5, 'weight_decay': 0.0,
    }


def test_optimizer_config_validation():
    with pytest.raises(ValueError):
        AdamWConfig(lr=-1.0)
    with pytest.raises(ValueError):
        AdamWConfig(weight_decay=-1.0)
    with pytest.raises(ValueError):
        MuonConfig(momentum=1.0)
    with pytest.raises(ValueError):
        MuonConfig(ns_steps=0)
    with pytest.raises(ValueError):
        RowSparseAdamConfig(eps=-1e-8)
    with pytest.raises(ValueError):
        ZeroRedundancyConfig(shard_mode='bad')
    with pytest.raises(ValueError):
        ZeroRedundancyConfig(grad_clip_norm=-1.0)
    with pytest.raises(ValueError):
        JointMuonAdamWConfig(muon_lr_multiplier=0.0)
    with pytest.raises(ValueError):
        JointMuonAdamWConfig(muon_lr=-1.0)


def test_optimizer_config_build():
    linear = torch.nn.Linear(4, 4)
    adamw = AdamWConfig(lr=1e-3).build(linear.parameters())
    assert type(adamw).__name__ == 'AdamW'

    matrix = torch.nn.Parameter(torch.randn(4, 4))
    muon = MuonConfig(lr=2e-3, momentum=0.9, ns_steps=3).build([matrix])
    assert type(muon).__name__ == 'Muon'
    assert muon.param_groups[0]['lr'] == 2e-3

    row_sparse = RowSparseAdamConfig(lr=1e-3).build([matrix])
    assert type(row_sparse).__name__ == 'RowSparseAdam'

    zero = ZeroRedundancyConfig(enabled=False)
    assert zero.wrap(adamw) is adamw


def test_joint_config_build_lr_and_exclude():
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    named = list(net.named_parameters())
    cfg = JointMuonAdamWConfig(
        adamw=AdamWConfig(lr=2e-4, weight_decay=0.05),
        muon=MuonConfig(momentum=0.9, nesterov=False, ns_steps=3),
        muon_lr_multiplier=5.0,
    )
    optimizer = cfg.build(named)
    assert isinstance(optimizer, JointOptimizer)
    assert set(optimizer._optimizers) == {'adamw', 'muon'}
    assert optimizer._optimizers['muon'].param_groups[0]['lr'] == pytest.approx(1e-3)
    assert optimizer._optimizers['adamw'].param_groups[0]['lr'] == pytest.approx(2e-4)

    # explicit muon_lr wins over the multiplier
    optimizer = JointMuonAdamWConfig(
        muon_lr=7e-4, muon_lr_multiplier=2.0,
    ).build(named)
    assert optimizer._optimizers['muon'].param_groups[0]['lr'] == pytest.approx(7e-4)

    # exclude every 2-D parameter from Muon -> AdamW-only joint optimizer
    optimizer = JointMuonAdamWConfig(
        exclude_muon_fn=lambda name, param: True,
    ).build(named)
    assert set(optimizer._optimizers) == {'adamw'}


def test_pipeline_configs_share_common_mixins():
    assert issubclass(PretrainConfig, CompileMixin)
    assert issubclass(PretrainConfig, CheckpointMixin)
    assert issubclass(PretrainConfig, OptimizerMixin)
    assert issubclass(SFTConfig, CompileMixin)
    assert issubclass(SFTConfig, CheckpointMixin)
    assert issubclass(SFTConfig, OptimizerMixin)
    assert issubclass(DPOConfig, OptimizerMixin)
    assert issubclass(DPOConfig, RLCompileMixin)
    assert issubclass(GRPOConfig, OptimizerMixin)
    assert issubclass(GRPOConfig, RLCompileMixin)

    # Shared fields keep their historical flat names and defaults.
    pre = PretrainConfig()
    assert pre.compiled is True
    assert pre.compile_step is False
    assert pre.compile_mode == 'default'
    assert pre.gradient_checkpointing is None
    assert pre.ce_chunk_size is None
    assert pre.fused_linear_ce is None
    assert pre.prefetch_batches is None
    assert pre.distributed_optimizer is False
    assert pre.optimizer_fused is None
    assert pre.save_every_steps == 2000
    assert pre.keep_last == 3
    assert pre.stream_shards is False

    sft = SFTConfig()
    assert sft.compiled is None
    assert sft.compile_step is False
    assert sft.save_every_steps == 2000
    assert sft.distributed_optimizer is False
    assert sft.learning_rate == 5e-5

    dpo = DPOConfig()
    assert dpo.compile_ref is True
    assert dpo.use_gradient_checkpointing is True
    assert dpo.disable_dropout is True
    assert dpo.distributed_optimizer is False
    assert dpo.optimizer_fused is None
    assert dpo.learning_rate == 5e-7

    grpo = GRPOConfig()
    assert grpo.compile_ref is True
    assert grpo.use_gradient_checkpointing is True
    assert grpo.disable_dropout is True
    assert grpo.distributed_optimizer is False
    assert grpo.learning_rate == 1e-6

    for cls in (PretrainConfig, SFTConfig, DPOConfig, GRPOConfig):
        cfg = cls()
        data = cfg.to_dict()
        cfg2 = cls(**data)
        assert cfg2.to_dict() == data

    # Subclass overrides of shared fields still work.
    assert PretrainConfig(compile_step=True, distributed_optimizer=True).compile_step is True
    assert SFTConfig(compiled=True, keep_last=5).keep_last == 5
    assert DPOConfig(compile_ref=False).compile_ref is False
    assert GRPOConfig(optimizer_fused=True).optimizer_fused is True


def test_plan_configs_roundtrip():
    steps = TrainingStepsConfig(
        tokens_per_step=1024, model_size=1024,
        min_tokens=1024, recommended_tokens=2048, overtrain_tokens=4096,
        min_steps=1, recommended_steps=2, overfit_steps=4,
    )
    assert steps.to_dict()['tokens_per_step'] == 1024
    assert TrainingStepsConfig(**steps.to_dict()).overfit_steps == 4

    params = ContextTrainingParams(total_token_budget=50.0)
    schedule = calculate_training_schedule(params, 2048)
    assert isinstance(schedule['input_parameters'], dict)
    assert schedule['input_parameters']['base_context'] == 1024
    assert len(schedule['stages']) == 3

    stage = Stage(name='s', seq_len=16, chunk_len=16, batch_size=2,
                  tokens=32, steps=1)
    plan = TrainingPlan(total_tokens=32, total_steps=1, stages=[stage],
                        step_mode='min')
    data = plan.to_dict()
    assert data['stages'][0]['name'] == 's'
    plan2 = TrainingPlan(**data)
    assert isinstance(plan2.stages[0], Stage)
    assert plan2.stages[0].name == 's'
    assert plan2.to_dict() == data
