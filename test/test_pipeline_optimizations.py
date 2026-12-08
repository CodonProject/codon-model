'''训练链路优化项的回归测试（对应 docs/pipeline.md「训练加速」与「梯度累积」）。

覆盖：
- SFT compile_step / fused AdamW 配置真正传到优化器与编译包装；
- Pretrain/SFT 梯度累积按 batch 维切微批、只 step 一次；
- Engram 大表 checkpoint 的自动分片判定与分片续训路径；
- DPO/GRPO 共用的 Engram 感知优化器分组（表 → RowSparseAdam，稠密 → AdamW）；
- autocast dtype 跟随权重、RMSNorm 融合路径的 weight cast。
'''
import contextlib
import copy
import os
from unittest import mock

import pytest
import torch
import torch.nn as nn

from codon.block.norm import RMSNorm
from codon.motif.motif_a1 import MotifA1
from codon.optim import RowSparseAdam
from codon.pipeline.base import (
    BasicPipeline, forward_accepted_kwargs, move_to_device, slice_batch_value,
    split_chunk_slices,
)
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline
from codon.pipeline.rl.utils import build_lm_optimizers
from codon.pipeline.sft import SFTConfig, SFTPipeline, SFTStage
from codon.utils.lifecycle import ExitManager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = 64


def _scratch(name):
    path = os.path.join(ROOT, 'dev', f'_opt_{name}_{os.urandom(5).hex()}')
    os.makedirs(path, exist_ok=True)
    return path


class _FakeTokenizer:
    class _Fast:
        eos_token_id = 0

    fast_tokenizer = _Fast()


def _tiny_model(with_engram=False):
    return MotifA1(
        vocab_size=VOCAB, model_dim=16, num_layers=1, num_heads=2,
        num_kv_heads=1, dropout=0.0,
        engram_layers=[0] if with_engram else None,
        engram_kwargs=dict(num_heads=2, head_dim=4, table_size=7,
                           zero_init_output=False) if with_engram else None,
    )


def _pretrain_config(ckpt_dir, **overrides):
    kwargs = dict(
        compiled=False, use_progress=False, save_every_steps=0,
        sanity_every_steps=0, ckpt_dir=ckpt_dir,
        base_context=8, target_context=8, global_batch_tokens=64,
    )
    kwargs.update(overrides)
    return PretrainConfig(**kwargs)


def _sft_config(ckpt_dir, **overrides):
    kwargs = dict(
        compiled=False, use_progress=False, save_every_steps=0,
        probe_every_steps=0, ckpt_dir=ckpt_dir, lora=None,
    )
    kwargs.update(overrides)
    return SFTConfig(**kwargs)


def _stage():
    ids = torch.randint(1, VOCAB, (2, 8))
    batch = {'input_ids': ids, 'labels': ids.clone()}
    return SFTStage(name='s0', dataset=[batch], epochs=1)


def _setup(pipe):
    with mock.patch.object(ExitManager, 'register', lambda self, fn=None, *a, **k: fn):
        pipe.setup()


# ---------------------------------------------------------------------------
# 通用切分工具
# ---------------------------------------------------------------------------

def test_split_chunk_slices_cover_range():
    chunks = split_chunk_slices(5, 2)
    assert [c.start for c in chunks] == [0, 2]
    assert [c.stop for c in chunks] == [2, 5]

    chunks = split_chunk_slices(1, 8)
    assert chunks == [slice(0, 1)]


def test_slice_batch_value_only_slices_matching_batch_dim():
    value = torch.arange(24).reshape(3, 8)
    sliced = slice_batch_value(value, slice(1, 3), 3)
    assert sliced.shape == (2, 8)
    shared = torch.zeros(8)                      # 与 batch 维无关
    assert slice_batch_value(shared, slice(1, 3), 3) is shared


# ---------------------------------------------------------------------------
# SFT：compile_step / fused AdamW / 梯度累积
# ---------------------------------------------------------------------------

def test_sft_compile_step_compiles_fwd_loss_bwd():
    pipe = SFTPipeline(_tiny_model(), _FakeTokenizer(), stages=[_stage()],
                       config=_sft_config(_scratch('cs'), compile_step=True))

    def identity(fn, **_kwargs):
        return fn

    with mock.patch('codon.pipeline.sft.torch.compile', side_effect=identity) as compiled:
        step_fn = pipe._get_step_fn()
    assert step_fn.__func__ is SFTPipeline._fwd_loss_bwd
    assert compiled.call_count == 1
    assert compiled.call_args.kwargs['dynamic'] is False


def test_sft_fused_adamw_flag_reaches_optimizer_builder():
    ckpt = _scratch('fused')
    pipe = SFTPipeline(_tiny_model(), _FakeTokenizer(), stages=[_stage()],
                       config=_sft_config(ckpt, optimizer_fused=True))
    calls = []

    def fake_build(params, **kwargs):
        calls.append(dict(kwargs))
        kwargs = dict(kwargs)
        kwargs['fused'] = False                  # CPU 上强制构造普通 AdamW
        return torch.optim.AdamW(params, **kwargs)

    with mock.patch('codon.pipeline.sft.build_adamw', side_effect=fake_build):
        _setup(pipe)
    assert calls and calls[0]['fused'] is True


def test_sft_grad_accum_splits_batch_and_steps_once():
    ckpt = _scratch('ga')
    pipe = SFTPipeline(_tiny_model(), _FakeTokenizer(), stages=[_stage()],
                       config=_sft_config(ckpt, grad_accum_steps=2))
    _setup(pipe)
    calls = {'n': 0}
    orig = pipe._get_step_fn()

    def spy(kwargs, labels, loss_scale=1.0):
        calls['n'] += 1
        return orig(kwargs, labels, loss_scale)

    pipe._step_fn = spy
    step_spy = mock.Mock(wraps=pipe._optimizer.step)
    pipe._optimizer.step = step_spy
    batch = pipe._stages[0].dataset[0]
    metrics = pipe.train_step(batch)
    assert calls['n'] == 2, 'B=2 + grad_accum_steps=2 应切成两个微批'
    assert step_spy.call_count == 1, '只在所有微批反向完之后 step 一次'
    assert metrics['loss/train'] == pytest.approx(metrics['loss/train'])


# ---------------------------------------------------------------------------
# Pretrain：梯度累积 / 自动分片 / 分片续训路径
# ---------------------------------------------------------------------------

def test_pretrain_grad_accum_splits_batch_and_steps_once():
    ckpt = _scratch('pga')
    pipe = PretrainPipeline(_tiny_model(), _FakeTokenizer(),
                            _pretrain_config(ckpt, grad_accum_steps=2))
    _setup(pipe)
    calls = {'n': 0}
    orig = pipe._get_step_fn()

    def spy(kwargs, labels, loss_scale=1.0):
        calls['n'] += 1
        return orig(kwargs, labels, loss_scale)

    pipe._step_fn = spy
    step_spy = mock.Mock(wraps=pipe._optimizer.step)
    pipe._optimizer.step = step_spy
    ids = torch.randint(1, VOCAB, (2, 8))
    import types
    batch = (types.SimpleNamespace(seq_len=8), ids, ids.clone())
    metrics = pipe.train_step(batch)
    assert calls['n'] == 2
    assert step_spy.call_count == 1
    assert metrics['loss/train'] == pytest.approx(metrics['loss/train'])


def _collect_grads(model):
    return {n: p.grad.detach().clone()
            for n, p in model.named_parameters() if p.grad is not None}


def test_pretrain_grad_accum_gradients_match_full_batch():
    '''微批 loss 按 token 占比缩放后，累积梯度应与一次性大 batch 的梯度一致。'''
    import types

    ckpt = _scratch('pgrad')
    ids = torch.randint(1, VOCAB, (2, 8))

    def grads_for(accum):
        torch.manual_seed(0)
        model = _tiny_model()
        cfg = _pretrain_config(ckpt, grad_accum_steps=accum)
        cfg.grad_clip_norm = 0.0  # 关闭裁剪，比较原始梯度
        pipe = PretrainPipeline(model, _FakeTokenizer(), cfg)
        # 关闭 bf16 autocast：矩阵乘在 bf16 下按 batch 大小分块累加，会有 ~1e-3 的
        # 舍入差异；这里验证的是缩放数学本身，必须在 fp32 下逐位比较。
        with mock.patch.object(torch, 'autocast', lambda *a, **k: contextlib.nullcontext()):
            _setup(pipe)
            for opt in pipe.optimizers().values():
                opt.step = lambda: None  # 不 step，保留 .grad 供比较
            batch = (types.SimpleNamespace(seq_len=8), ids, ids.clone())
            pipe.train_step(batch)
        return _collect_grads(model)

    full = grads_for(accum=1)
    micro = grads_for(accum=2)
    assert set(full) == set(micro) and full
    for name in full:
        torch.testing.assert_close(micro[name], full[name], atol=1e-6, rtol=1e-5,
                                   msg=f'{name}: 梯度累积与整批梯度不一致')


def test_sft_grad_accum_gradients_match_full_batch():
    '''SFT shift 后的 CE 也按有效 token 占比缩放，累积梯度与整批一致。'''
    ckpt = _scratch('sgrad')
    ids = torch.randint(1, VOCAB, (2, 8))
    batch = {'input_ids': ids, 'labels': ids.clone()}

    def grads_for(accum):
        torch.manual_seed(0)
        model = _tiny_model()
        pipe = SFTPipeline(model, _FakeTokenizer(),
                           stages=[SFTStage(name='s0', dataset=[batch], epochs=1)],
                           config=_sft_config(ckpt, grad_accum_steps=accum,
                                              lora=None, grad_clip_norm=0.0))
        with mock.patch.object(torch, 'autocast', lambda *a, **k: contextlib.nullcontext()):
            _setup(pipe)
            pipe._optimizer.step = lambda: None
            pipe._scheduler.step = lambda: None
            pipe.train_step(batch)
        return _collect_grads(model)

    full = grads_for(accum=1)
    micro = grads_for(accum=2)
    assert set(full) == set(micro) and full
    for name in full:
        torch.testing.assert_close(micro[name], full[name], atol=1e-6, rtol=1e-5,
                                   msg=f'{name}: SFT 梯度累积与整批梯度不一致')


def test_pretrain_auto_shard_follows_table_bytes():
    model = _tiny_model(with_engram=True)
    pipe = PretrainPipeline(model, _FakeTokenizer(),
                            _pretrain_config(_scratch('shard'), auto_shard_threshold_bytes=1))
    _setup(pipe)
    assert pipe._engram_table_bytes() > 1
    assert pipe._sharded_checkpoint_enabled()

    pipe2 = PretrainPipeline(_tiny_model(with_engram=True), _FakeTokenizer(),
                             _pretrain_config(_scratch('shard2'),
                                              auto_shard_threshold_bytes=10 ** 18))
    _setup(pipe2)
    assert not pipe2._sharded_checkpoint_enabled()

    # 显式打开时不受阈值影响；显式关闭 auto 时只认 sharded_checkpoint
    cfg = _pretrain_config(_scratch('shard3'), auto_shard_threshold_bytes=10 ** 18,
                           sharded_checkpoint=True)
    pipe3 = PretrainPipeline(_tiny_model(with_engram=True), _FakeTokenizer(), cfg)
    _setup(pipe3)
    assert pipe3._sharded_checkpoint_enabled()


def test_pretrain_auto_resume_path_uses_rank_file_when_sharded():
    ckpt = _scratch('resume')
    pipe = PretrainPipeline(_tiny_model(with_engram=True), _FakeTokenizer(),
                            _pretrain_config(ckpt))
    with mock.patch.object(PretrainPipeline, '_sharded_checkpoint_enabled',
                           lambda self: True):
        open(os.path.join(ckpt, 'last.pt.rank0.pt'), 'wb').close()
        assert pipe._auto_resume_path() == os.path.join(ckpt, 'last.pt.rank0.pt')

        os.remove(os.path.join(ckpt, 'last.pt.rank0.pt'))
        open(os.path.join(ckpt, 'last.pt'), 'wb').close()
        assert pipe._auto_resume_path() == os.path.join(ckpt, 'last.pt')

    os.remove(os.path.join(ckpt, 'last.pt'))
    with mock.patch.object(PretrainPipeline, '_sharded_checkpoint_enabled',
                           lambda self: True):
        assert pipe._auto_resume_path() is None


def test_move_to_device_recurses_lists_tuples_and_dicts():
    moved = move_to_device({'a': [torch.zeros(2), (torch.ones(2), None)]}, 'meta')
    assert moved['a'][0].device.type == 'meta'
    assert moved['a'][1][0].device.type == 'meta'
    assert moved['a'][1][1] is None


# ---------------------------------------------------------------------------
# RL：Engram 感知优化器
# ---------------------------------------------------------------------------

def test_build_lm_optimizers_groups_engram_tables():
    model = _tiny_model(with_engram=True)
    optimizers, table_ids = build_lm_optimizers(
        model, lr=1e-6, weight_decay=0.0)
    assert set(optimizers) == {'main', 'engram_tables'}
    assert isinstance(optimizers['engram_tables'], RowSparseAdam)
    eng = model.engrams['0']
    assert id(eng.tables) in table_ids
    assert eng.config.sparse_grad is True
    main_param_ids = {id(p) for group in optimizers['main'].param_groups
                      for p in group['params']}
    assert id(eng.tables) not in main_param_ids


def test_build_lm_optimizers_plain_model_has_no_table_group():
    optimizers, table_ids = build_lm_optimizers(
        _tiny_model(with_engram=False), lr=1e-6, weight_decay=0.0)
    assert set(optimizers) == {'main'}
    assert table_ids == set()


# ---------------------------------------------------------------------------
# autocast dtype / RMSNorm 融合
# ---------------------------------------------------------------------------

class _MiniPipe(BasicPipeline):
    def train_step(self, batch):
        return {}

    def state_payload(self):
        return {}

    def load_state_payload(self, payload):
        pass


def test_amp_dtype_follows_model_weights():
    pipe = _MiniPipe(device='cpu')
    pipe._model = nn.Linear(4, 4)
    assert pipe._amp_dtype() == torch.bfloat16
    pipe._model = nn.Linear(4, 4).half()
    assert pipe._amp_dtype() == torch.float16


def test_rmsnorm_casts_weight_to_input_dtype_for_fused_kernel():
    norm = RMSNorm(8)
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    seen = {}
    real = torch.nn.functional.rms_norm

    def spy(inp, shape, weight=None, eps=0.0):
        seen['dtype'] = weight.dtype
        return real(inp, shape, weight=weight, eps=eps)

    with mock.patch('codon.block.norm.F.rms_norm', side_effect=spy):
        out = norm(x)
    assert out.dtype == torch.bfloat16
    assert seen['dtype'] == torch.bfloat16, '融合 kernel 需要 weight 与输入同 dtype'
    assert norm.gamma.dtype == torch.float32, '参数本身不应被改写'


def test_forward_accepted_kwargs_is_cached_per_model():
    model = nn.Linear(4, 4)
    with mock.patch('codon.pipeline.base.inspect.signature',
                    wraps=__import__('inspect').signature) as spy:
        first = forward_accepted_kwargs(model)
        second = forward_accepted_kwargs(model)
        assert spy.call_count == 1, '签名检查应只在首次调用时发生'
    assert first == second
    assert {'input'} <= first


def test_forward_accepted_kwargs_returns_none_for_kwargs_accepting_forward():
    class _AcceptsKwargs(nn.Module):
        def forward(self, input_ids, **kwargs):
            return input_ids

    assert forward_accepted_kwargs(_AcceptsKwargs()) is None


def test_row_sparse_adam_handles_duplicate_rows_after_coalesce():
    # coalesce 后行号有序：unique_consecutive 必须与旧的 unique 语义一致。
    param = torch.zeros(2, 16, 4)
    grad = torch.zeros(2, 16, 4)
    grad[0, 3] = 1.0
    grad[0, 3] += 1.0          # 同一行的重复贡献（coalesce 会合并）
    grad[1, 7] = -2.0
    param.grad = grad.to_sparse()
    opt = RowSparseAdam([param], lr=1e-2)
    opt.step()
    # 第一个 Adam 步对每个被触碰的行做 sign(g) 更新（bias-corrected）。
    assert torch.allclose(param[0, 3], torch.full((4,), -1e-2), atol=1e-6)
    assert torch.allclose(param[1, 7], torch.full((4,), 1e-2), atol=1e-6)
    # 其余行不更新。
    assert param[0, 0].abs().sum() == 0 and param[0, 4].abs().sum() == 0


def test_run_sanity_check_preserves_eval_mode():
    from codon.kit.train import run_sanity_check

    class _EncDec:
        eos_token_id = 0

        def encode(self, text):
            return [1, 2, 3]

        def decode(self, ids):
            return 'ok'

    class _Tok:
        fast_tokenizer = _EncDec()

    model = _tiny_model()
    model.eval()
    text = run_sanity_check(model, _Tok(), torch.device('cpu'), 0, step=1)
    assert text == 'ok'
    assert model.training is False       # 原本 eval 的模型不能被打回 train
    model.train()
    run_sanity_check(model, _Tok(), torch.device('cpu'), 0, step=2)
    assert model.training is True        # 原本 train 的模型保持 train


def test_evaluate_failure_restores_training_phase():
    from codon.pipeline.base import PipelinePhase

    scratch = _scratch('evalfail')

    class _BadEval(PretrainPipeline):
        def evaluate(self, dataset=None):
            raise RuntimeError('eval boom')

    pipe = _BadEval(
        model=_tiny_model(),
        tokenizer=_FakeTokenizer(),
        config=_pretrain_config(scratch, save_every_steps=0),
    )
    data = [list(range(1, 201))]
    with mock.patch.object(ExitManager, 'register', lambda self, fn=None, *a, **k: fn):
        with pytest.raises(RuntimeError, match='eval boom'):
            pipe.train(data, num_epochs=1, steps_per_epoch=1,
                       eval_every_epochs=1, eval_dataset=data)
    assert pipe.state.phase == PipelinePhase.TRAINING

