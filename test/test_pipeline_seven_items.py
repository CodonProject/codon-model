'''Regression tests for the 7 pipeline optimizations (m01909).

Covers:
1. per-rank ZeRO checkpoint naming / resume decoupled from Engram table sharding;
2. data-parallel rank sharding for pretrain / SFT / RL data streams;
3. SFT / RL ZeRO + EP optimizer wiring (grouping, sharding, padding);
4. evaluate chunked cross-entropy;
5. deferred metrics synchronization;
6. DecodeGraph integration is covered in test_decode_graph.py;
7. SFT auto-compile resolution and streaming sharded checkpoint I/O.
'''
import math
import os
from unittest import mock

import pytest
import torch

from codon.data.chunked import ChunkedTokenStream
from codon.motif.motif_a1 import MotifA1
from codon.pipeline.base import BasicPipeline, MetricsTracker
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline
from codon.pipeline.sft import (
    SFTConfig, SFTPipeline, SFTStage, _resolve_sft_compile,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = 64


def _scratch(name):
    path = os.path.join(ROOT, 'dev', f'_seven_{name}_{os.urandom(5).hex()}')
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


def _stage(dataset=None, epochs=1):
    if dataset is None:
        ids = torch.randint(1, VOCAB, (2, 8))
        dataset = [{'input_ids': ids, 'labels': ids.clone()}]
    return SFTStage(name='s0', dataset=dataset, epochs=epochs)


# ---------------------------------------------------------------------------
# (2) data-parallel rank sharding
# ---------------------------------------------------------------------------

def test_chunked_stream_shards_records_by_rank():
    records = [{'input_ids': [1, 2]}, {'input_ids': [3, 4]},
               {'input_ids': [5, 6]}, {'input_ids': [7, 8]}]
    outs = []
    for rank in (0, 1):
        stream = ChunkedTokenStream(
            records, chunk_len=3, batch_size=1, seq_len=2,
            eos_token_id=9, rank=rank, world_size=2)
        outs.append([(inp.tolist(), lab.tolist()) for inp, lab in stream.iter_from(0)])
    assert outs[0] == [([[1, 2]], [[2, 9]]), ([[5, 6]], [[6, 9]])]
    assert outs[1] == [([[3, 4]], [[4, 9]]), ([[7, 8]], [[8, 9]])]


def test_sft_iterate_epochs_shards_by_rank():
    batches = [{'input_ids': torch.randint(1, VOCAB, (2, 4)),
                'labels': torch.randint(1, VOCAB, (2, 4))} for _ in range(5)]
    pipe = SFTPipeline(_tiny_model(), _FakeTokenizer(),
                       stages=[SFTStage(name='s', dataset=batches, epochs=2)],
                       config=_sft_config(_scratch('sh')))
    with mock.patch('codon.distributed.rank_world', return_value=(1, 2)):
        gen = pipe.iterate_epochs(batches)
        local = next(gen)
    assert local == [batches[1], batches[3]]


def test_sft_iterate_epochs_pads_for_zero_or_ep():
    batches = [{'input_ids': torch.randint(1, VOCAB, (2, 4)),
                'labels': torch.randint(1, VOCAB, (2, 4))} for _ in range(5)]
    pipe = SFTPipeline(_tiny_model(), _FakeTokenizer(),
                       stages=[SFTStage(name='s', dataset=batches, epochs=2)],
                       config=_sft_config(_scratch('shp'), distributed_optimizer=True))
    with mock.patch('codon.distributed.rank_world', return_value=(1, 2)):
        local = next(pipe.iterate_epochs(batches))
    assert local == [batches[1], batches[3], batches[1]]


def test_sft_shard_stage_dataset_pads_with_rank_local_cycle():
    local = SFTPipeline._shard_stage_dataset(list(range(5)), 1, 2, pad=True)
    assert local == [1, 3, 1]
    plain = SFTPipeline._shard_stage_dataset(list(range(5)), 1, 2, pad=False)
    assert plain == [1, 3]
    assert SFTPipeline._shard_stage_dataset(list(range(5)), 0, 1) == list(range(5))


def test_pretrain_ensure_runner_passes_rank_world():
    import codon.pipeline.pretrain as pretrain_mod
    pipe = PretrainPipeline(_tiny_model(), _FakeTokenizer(),
                            _pretrain_config(_scratch('pr')))
    with mock.patch.object(pretrain_mod, 'StatefulPlanRunner',
                           return_value=mock.MagicMock()) as ctor, \
         mock.patch('codon.distributed.rank_world', return_value=(1, 2)):
        pipe._ensure_runner(['data'])
    assert ctor.call_args.kwargs['rank'] == 1
    assert ctor.call_args.kwargs['world_size'] == 2


def test_rl_shard_batches_yields_rank_local_batches():
    from codon.pipeline.rl.utils import shard_batches
    data = list(range(9))
    with mock.patch('codon.distributed.rank_world', return_value=(1, 2)), \
         mock.patch('random.shuffle', lambda *a, **k: None):
        batches = next(shard_batches(data, batch_size=2, shuffle=True, pad=True))
    assert batches == [[1, 3], [5, 7], [1]]
    with mock.patch('codon.distributed.rank_world', return_value=(0, 2)), \
         mock.patch('random.shuffle', lambda *a, **k: None):
        batches0 = next(shard_batches(data, batch_size=2, shuffle=True, pad=False))
    assert batches0 == [[0, 2], [4, 6], [8]]


# ---------------------------------------------------------------------------
# (1) ZeRO checkpoint naming decoupled from Engram sharding
# ---------------------------------------------------------------------------

def test_pretrain_checkpoint_rank_suffix_follows_zero():
    ckpt = _scratch('zc')
    pipe = PretrainPipeline(_tiny_model(), _FakeTokenizer(),
                            _pretrain_config(ckpt, distributed_optimizer=True))
    base = os.path.join(ckpt, 'last.pt')
    with mock.patch.object(pipe, '_distributed_rank_world', return_value=(1, 2)):
        assert pipe._zero_checkpoint_sharded()
        assert pipe._checkpoint_rank_sharded()
        assert pipe._rank_checkpoint_path(base) == base + '.rank1.pt'
        assert pipe._rank_checkpoint_path(base + '.rank1.pt') == base + '.rank1.pt'
        # Engram auto-sharding stays on when distributed_optimizer is off
    pipe2 = PretrainPipeline(_tiny_model(with_engram=True), _FakeTokenizer(),
                             _pretrain_config(_scratch('zc2'),
                                              auto_shard_threshold_bytes=10 ** 18))
    assert not pipe2._zero_checkpoint_sharded()
    assert not pipe2._checkpoint_rank_sharded()


def test_sft_checkpoint_rank_suffix_follows_zero():
    ckpt = _scratch('szc')
    pipe = SFTPipeline(_tiny_model(), _FakeTokenizer(), stages=[_stage()],
                       config=_sft_config(ckpt, distributed_optimizer=True))
    with mock.patch('codon.pipeline.parallel.distributed_rank_world',
                    return_value=(0, 2)):
        assert pipe._checkpoint_rank_sharded()
        assert pipe._rank_checkpoint_path('/tmp/x.pt') == '/tmp/x.pt.rank0.pt'
    pipe2 = SFTPipeline(_tiny_model(), _FakeTokenizer(), stages=[_stage()],
                        config=_sft_config(ckpt))
    with mock.patch('codon.pipeline.parallel.distributed_rank_world',
                    return_value=(0, 2)):
        assert not pipe2._checkpoint_rank_sharded()
        assert pipe2._rank_checkpoint_path('/tmp/x.pt') == '/tmp/x.pt'


# ---------------------------------------------------------------------------
# (4) evaluate chunked cross-entropy
# ---------------------------------------------------------------------------

def test_pretrain_evaluate_uses_chunked_ce_when_configured():
    import codon.pipeline.pretrain as pretrain_mod
    pipe = PretrainPipeline(_tiny_model(), _FakeTokenizer(),
                            _pretrain_config(_scratch('ev')))
    pipe._ce_chunk_size = 2
    ids = torch.randint(1, VOCAB, (2, 8))
    with mock.patch.object(pretrain_mod, 'chunked_cross_entropy',
                           wraps=pretrain_mod.chunked_cross_entropy) as spy:
        out = pipe.evaluate([(ids, ids.clone())])
    assert spy.call_count == 1
    assert 'loss/eval' in out and math.isfinite(out['loss/eval'])


# ---------------------------------------------------------------------------
# (5) deferred metrics synchronization
# ---------------------------------------------------------------------------

def test_metrics_tracker_keeps_device_scalars_without_sync():
    tracker = MetricsTracker()
    for i in range(3):
        tracker.log({'loss/train': torch.tensor(float(i))})
    history = tracker._history['loss/train']
    assert all(torch.is_tensor(v) for v in history)
    assert tracker.last('loss/train') == pytest.approx(2.0)
    assert tracker.snapshot()['loss/train'] == pytest.approx(1.0)
    assert tracker.get('loss/train') == pytest.approx([0.0, 1.0, 2.0])


def test_metrics_tracker_still_rejects_bool_and_non_scalar():
    tracker = MetricsTracker()
    tracker.log({'flag': True, 'vector': torch.ones(2), 'n': 3})
    assert 'flag' not in tracker._history
    assert 'vector' not in tracker._history
    assert tracker.get('n') == [3.0]


# ---------------------------------------------------------------------------
# (7) SFT auto compile / streaming sharded checkpoint
# ---------------------------------------------------------------------------

def test_sft_compile_auto_resolution():
    assert _resolve_sft_compile(SFTConfig(compiled=True), 'cpu') is True
    assert _resolve_sft_compile(SFTConfig(compiled=False), 'cuda') is False
    assert _resolve_sft_compile(SFTConfig(compiled=None), 'cpu') is False
    with mock.patch('torch.cuda.is_available', return_value=True):
        assert _resolve_sft_compile(SFTConfig(compiled=None), 'cuda') is True
        assert _resolve_sft_compile(SFTConfig(compiled=None), 'cpu') is False


class _StreamPipe(BasicPipeline):
    def __init__(self):
        super().__init__(device='cpu')
        self.value = torch.arange(4.0)
        self.meta = {'a': [1, 2], 'b': (3, 4)}

    def train_step(self, batch):
        return {}

    def state_payload(self):
        return {'value': self.value,
                'nested': {'t': [torch.ones(2), torch.zeros(3)]},
                'info': self.meta}

    def load_state_payload(self, payload):
        self.value = payload['value']
        self.loaded = payload


def test_stream_shards_checkpoint_roundtrip(tmp_path):
    pipe = _StreamPipe()
    path = str(tmp_path / 'ckpt.pt')
    pipe.save_checkpoint(path, wait=False, stream_shards=True, shard_bytes=16)
    pipe.value.fill_(99.0)
    pipe.wait_checkpoint()
    assert os.path.isdir(path)
    files = sorted(os.listdir(path))
    assert 'meta.pt' in files
    assert sum(f.startswith('shard-') for f in files) >= 2

    restored = _StreamPipe()
    restored.value = torch.zeros(4)
    restored.load_checkpoint(path)
    assert restored.value.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert [t.tolist() for t in restored.loaded['nested']['t']] == [[1.0, 1.0], [0.0, 0.0, 0.0]]
    assert restored.loaded['info'] == {'a': [1, 2], 'b': (3, 4)}


def test_stream_shards_sync_overwrite_prunes_old_shards(tmp_path):
    pipe = _StreamPipe()
    path = str(tmp_path / 'ckpt.pt')
    pipe.save_checkpoint(path, stream_shards=True, shard_bytes=8)
    old_shards = {f for f in os.listdir(path) if f.startswith('shard-')}
    pipe.value.fill_(7.0)
    pipe.save_checkpoint(path, wait=True, stream_shards=True, shard_bytes=8)
    files = set(os.listdir(path))
    new_shards = {f for f in files if f.startswith('shard-')}
    assert new_shards and old_shards.isdisjoint(new_shards)
    assert 'meta.pt' in files
    restored = _StreamPipe()
    restored.load_checkpoint(path)
    assert restored.value.tolist() == [7.0] * 4
    # default single-file format stays untouched
    plain = str(tmp_path / 'plain.pt')
    pipe.save_checkpoint(plain, wait=False)
    pipe.wait_checkpoint()
    restored2 = _StreamPipe()
    restored2.load_checkpoint(plain)
    assert restored2.value.tolist() == [7.0] * 4


# ---------------------------------------------------------------------------
# (3) SFT / RL ZeRO + EP optimizer wiring
# ---------------------------------------------------------------------------

class _FakeZero(torch.optim.Optimizer):
    def __init__(self, inner, grad_clip_norm=None):
        super().__init__(inner.param_groups, {})
        self.inner = inner
        self.param_groups = inner.param_groups
        self.synced = False
        self.grad_clip_norm = grad_clip_norm

    def sync_from_params(self):
        self.synced = True

    def step(self, *a, **k):
        return self.inner.step(*a, **k)

    def zero_grad(self, *a, **k):
        return self.inner.zero_grad(*a, **k)


def test_sft_optimizer_groups_and_zero_wiring(monkeypatch):
    import codon.pipeline.parallel as parallel
    wrapped = []

    def fake_wrap_zero(opt, *, grad_clip_norm=None, shard_mode='element'):
        z = _FakeZero(opt, grad_clip_norm=grad_clip_norm)
        wrapped.append(z)
        return z

    monkeypatch.setattr(parallel, 'require_distributed', lambda *a, **k: None)
    monkeypatch.setattr(parallel, 'wrap_zero', fake_wrap_zero)
    pipe = SFTPipeline(_tiny_model(with_engram=True), _FakeTokenizer(),
                       stages=[_stage()],
                       config=_sft_config(_scratch('sftopt'),
                                          distributed_optimizer=True,
                                          grad_clip_norm=0.5))
    pipe._total_steps = 10
    pipe._build_optimizer_and_scheduler()
    assert set(pipe._optimizers) == {'main', 'engram_tables'}
    assert len(wrapped) == 1 and pipe._optimizers['main'] is wrapped[0]
    assert wrapped[0].grad_clip_norm == 0.5
    assert pipe._zero_manages_clipping is True
    # table params are only in the sparse optimizer, never in the ZeRO-wrapped main
    main_param_ids = {id(p) for g in wrapped[0].param_groups for p in g['params']}
    assert pipe._engram_table_ids.isdisjoint(main_param_ids)
    assert set(pipe._schedulers) == set(pipe._optimizers)


def test_rl_build_lm_optimizers_splits_zero_and_engram(monkeypatch):
    import codon.pipeline.parallel as parallel
    from codon.pipeline.rl.utils import build_lm_optimizers
    model = _tiny_model(with_engram=True)
    wrapped = []

    def fake_wrap_zero(opt, *, grad_clip_norm=None, shard_mode='element'):
        z = _FakeZero(opt, grad_clip_norm=grad_clip_norm)
        wrapped.append(z)
        return z

    monkeypatch.setattr(parallel, 'require_distributed', lambda *a, **k: None)
    monkeypatch.setattr(parallel, 'wrap_zero', fake_wrap_zero)
    optimizers, table_ids = build_lm_optimizers(
        model, lr=1e-3, weight_decay=0.01, distributed_optimizer=True,
        grad_clip_norm=1.0, optimizer_fused=False)
    assert optimizers['main'] is wrapped[0]
    assert wrapped[0].grad_clip_norm == 1.0
    assert 'engram_tables' in optimizers
    assert 'ep_experts' not in optimizers
    assert len(table_ids) >= 1
    main_param_ids = {id(p) for g in wrapped[0].param_groups for p in g['params']}
    assert table_ids.isdisjoint(main_param_ids)


def test_rl_token_logprobs_shift_and_mask():
    from codon.pipeline.rl.utils import token_logprobs
    logits = torch.zeros(1, 3, 5)
    labels = torch.tensor([[-100, 2, 3]])
    lp, mask = token_logprobs(logits, labels)
    assert mask.tolist() == [[1.0, 1.0]]
    assert torch.allclose(lp, torch.full((1, 2), math.log(1.0 / 5.0)))
