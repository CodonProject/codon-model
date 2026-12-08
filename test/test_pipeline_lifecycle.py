'''pipeline 生命周期回归：中断语义、checkpoint 路径、设备搬运与恢复细节。

这些行为在全库（Engram/MoE）的训练路径上都会踩到：
- Ctrl+C 曾被先标记为 INTERRUPTED、又被改回 FINISHED，导致 on_train_end 走「正常结束」分支；
- 分片 checkpoint 改写了实际文件名，但回调记录的仍是入参路径，keep_last 清理删不掉真实文件；
- load_checkpoint 在 setup() 之前做表同步（此时表还是随机初始化），且
  `_apply_payload` 在缺少 model 状态时会跳过表恢复。

这里用小模型（CPU 即可）把上述契约钉住。'''
import os
import shutil
from pathlib import Path
from unittest import mock

import pytest
import torch

from codon.motif.motif_a1 import MotifA1
from codon.pipeline.base import Callback, PipelinePhase, move_to_device
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline, _AutoCheckpoint
from codon.pipeline.sft import SFTConfig, SFTPipeline, SFTStage
from codon.utils.lifecycle import ExitManager

DIM, VOCAB = 16, 32
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRATCH = os.path.join(_ROOT, 'dev')


@pytest.fixture
def tmp_path():
    # 本机系统 temp 目录在沙箱里不可读（WinError 5），统一落在仓库 dev/ 下；
    # 也不能用 tempfile.mkdtemp——它建出的目录在此环境不可写。
    os.makedirs(_SCRATCH, exist_ok=True)
    path = os.path.join(_SCRATCH, f'_lifecycle_{os.urandom(6).hex()}')
    os.makedirs(path)
    try:
        yield Path(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


class _FakeFastTokenizer:
    eos_token_id = 0


class _FakeTokenizer:
    def __init__(self):
        self.fast_tokenizer = _FakeFastTokenizer()


def _tiny_model(with_engram=False):
    kwargs = dict(
        vocab_size=VOCAB, model_dim=DIM, num_layers=1,
        num_heads=2, num_kv_heads=1, dropout=0.0,
    )
    if with_engram:
        kwargs['engram_layers'] = [0]
        kwargs['engram_kwargs'] = dict(
            num_heads=2, head_dim=4, table_size=7, zero_init_output=False,
        )
    return MotifA1(**kwargs)


def _pretrain_config(tmp_path, **overrides):
    cfg = dict(
        compiled=False, use_progress=False, save_every_steps=10,
        sanity_every_steps=0, ckpt_dir=str(tmp_path),
        global_batch_tokens=64, base_context=8, target_context=8,
    )
    cfg.update(overrides)
    return PretrainConfig(**cfg)


def _pretrain(tmp_path, model=None, **overrides):
    pipe = PretrainPipeline(
        model or _tiny_model(), _FakeTokenizer(), _pretrain_config(tmp_path, **overrides),
    )
    with mock.patch.object(ExitManager, 'register', lambda self, fn=None, *a, **k: fn):
        pipe.setup()
    return pipe


def _tokens(n=256):
    return [[1 + (i % 30) for i in range(n)]]


class _Interrupting(Callback):
    def on_step_end(self, pipeline, metrics):
        raise KeyboardInterrupt


class _Exploding(Callback):
    def on_step_end(self, pipeline, metrics):
        raise RuntimeError('boom')


def test_keyboard_interrupt_ends_interrupted_not_finished(tmp_path):
    pipe = _pretrain(tmp_path)
    pipe.callbacks.append(_Interrupting())
    pipe.train(_tokens(), num_epochs=1, steps_per_epoch=1)

    assert pipe.state.interrupted
    assert pipe.state.phase is PipelinePhase.INTERRUPTED
    assert (tmp_path / 'interrupted.pt').exists()
    assert (tmp_path / 'last.pt').exists()
    # on_train_end 不应把中断当正常结束重复保存
    assert not (tmp_path / 'final.pt').exists()
    assert not (tmp_path / 'emergency.pt').exists()


def test_normal_end_saves_final(tmp_path):
    pipe = _pretrain(tmp_path)
    pipe.train(_tokens(), num_epochs=1, steps_per_epoch=1)

    assert pipe.state.phase is PipelinePhase.FINISHED
    assert not pipe.state.interrupted
    assert (tmp_path / 'final.pt').exists()
    assert (tmp_path / 'last.pt').exists()
    assert not (tmp_path / 'emergency.pt').exists()


def test_abnormal_exit_saves_emergency(tmp_path):
    pipe = _pretrain(tmp_path)
    pipe.callbacks.append(_Exploding())
    with pytest.raises(RuntimeError, match='boom'):
        pipe.train(_tokens(), num_epochs=1, steps_per_epoch=1)

    assert pipe.state.phase is not PipelinePhase.FINISHED
    assert (tmp_path / 'emergency.pt').exists()
    assert (tmp_path / 'last.pt').exists()
    assert not (tmp_path / 'final.pt').exists()


def test_sft_interrupt_ends_interrupted_not_finished(tmp_path):
    ids = torch.randint(1, VOCAB, (1, 12))
    stage = SFTStage(
        name='s1', dataset=[{'input_ids': ids, 'labels': ids.clone()}], epochs=1,
    )
    cfg = SFTConfig(
        use_progress=False, save_every_steps=10, probe_every_steps=0,
        lora=None, ckpt_dir=str(tmp_path),
    )
    pipe = SFTPipeline(_tiny_model(), _FakeTokenizer(), stages=[stage], config=cfg)
    with mock.patch.object(ExitManager, 'register', lambda self, fn=None, *a, **k: fn):
        pipe.setup()
    pipe.callbacks.append(_Interrupting())
    pipe.train(steps_per_epoch=1)

    assert pipe.state.interrupted
    assert pipe.state.phase is PipelinePhase.INTERRUPTED
    assert (tmp_path / 'interrupted.pt').exists()
    assert (tmp_path / 'last.pt').exists()
    assert not (tmp_path / 'final.pt').exists()


def test_move_to_device_recurses_dicts():
    value = {
        'a': [torch.zeros(1), (torch.zeros(1),)],
        'b': {'c': torch.zeros(2)},
        'd': 3,
    }
    moved = move_to_device(value, 'meta')

    assert isinstance(moved, dict)
    assert moved['a'][0].device.type == 'meta'
    assert moved['a'][1][0].device.type == 'meta'
    assert moved['b']['c'].device.type == 'meta'
    assert moved['d'] == 3


def test_save_checkpoint_returns_actual_path(tmp_path):
    pipe = _pretrain(tmp_path)
    expected = os.path.join(str(tmp_path), 'ckpt-1.pt')
    assert pipe.save_checkpoint(expected) == expected
    assert os.path.exists(expected)


def test_checkpoint_callback_tracks_rewritten_path(tmp_path):
    pipe = _pretrain(tmp_path)
    cb = _AutoCheckpoint(pipe, str(tmp_path / 'auto'), every_steps=None, keep_last=2)
    pipe.save_checkpoint = mock.Mock(return_value=os.path.join(str(tmp_path), 'ckpt.rank0.pt'))
    cb._save('ckpt')

    # 记录的是子类改写后的真实路径，keep_last 清理才不会删错文件
    assert cb._ckpts == [os.path.join(str(tmp_path), 'ckpt.rank0.pt')]


def test_load_checkpoint_does_not_sync_engram_tables_before_setup(tmp_path):
    pipe = _pretrain(tmp_path, model=_tiny_model(with_engram=True))
    with torch.no_grad():
        pipe._model.engrams['0'].tables.normal_(0, 0.5)
    saved = pipe._model.engrams['0'].tables.detach().clone()
    path = pipe.save_checkpoint(os.path.join(str(tmp_path), 'engram.pt'))

    fresh_model = _tiny_model(with_engram=True)
    fresh = PretrainPipeline(fresh_model, _FakeTokenizer(), _pretrain_config(tmp_path))
    with mock.patch.object(
        PretrainPipeline, '_sync_engram_tables',
        side_effect=AssertionError('load_checkpoint must not sync tables before setup'),
    ):
        fresh.load_checkpoint(path)
    with mock.patch.object(ExitManager, 'register', lambda self, fn=None, *a, **k: fn):
        fresh.setup()

    assert torch.equal(fresh_model.engrams['0'].tables, saved)


def test_apply_payload_restores_tables_without_model_state(tmp_path):
    source = _pretrain(tmp_path, model=_tiny_model(with_engram=True))
    with torch.no_grad():
        source._model.engrams['0'].tables.normal_(0, 0.5)
    saved = source._model.engrams['0'].tables.detach().clone()
    # 名字必须是 named_modules() 里的全名（如 'engrams.0'），恢复按名字匹配
    payload = {
        'model': None,
        'engram': [
            {'name': name, 'meta': module.checkpoint_meta()}
            for name, module in source._engram_modules()
        ],
    }

    target = _pretrain(tmp_path, model=_tiny_model(with_engram=True))
    target._apply_payload(payload)

    assert torch.equal(target._model.engrams['0'].tables, saved)
