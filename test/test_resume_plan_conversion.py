'''Resuming a pretrain run with a different --batch-tokens / context plan.'''
import torch

from codon.motif.motif_a1 import MotifA1
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline


class _FakeTokenizer:
    class _Fast:
        eos_token_id = 0

    fast_tokenizer = _Fast()


def _pipeline(ckpt_dir, **overrides):
    kwargs = dict(
        compiled=False, use_progress=False, save_every_steps=0,
        sanity_every_steps=0, ckpt_dir=str(ckpt_dir),
        base_context=8, target_context=8, global_batch_tokens=64,
    )
    kwargs.update(overrides)
    model = MotifA1(
        vocab_size=64, model_dim=16, num_layers=1, num_heads=2,
        num_kv_heads=1, dropout=0.0,
    )
    return PretrainPipeline(model, _FakeTokenizer(), PretrainConfig(**kwargs))


def test_convert_step_preserves_token_progress():
    pipe = PretrainPipeline.__new__(PretrainPipeline)
    old = [{'seq_len': 2048, 'chunk_len': 2049, 'steps': 10}]
    new = [{'seq_len': 2048, 'chunk_len': 8196, 'steps': 3}]
    # 5 old steps = 10,245 tokens = 1 new step + 2,049 tokens.
    assert pipe._convert_step(5, old, new) == (1, 0, 1)
    # A full plan cycle carries over proportionally.
    old_two = [{'seq_len': 8, 'chunk_len': 100, 'steps': 10},
               {'seq_len': 8, 'chunk_len': 100, 'steps': 10}]
    new_two = [{'seq_len': 8, 'chunk_len': 200, 'steps': 10}]
    assert pipe._convert_step(12, old_two, new_two) == (6, 0, 6)
    # 25 old steps = one cycle (2,000 tokens) + 500 tokens -> cycle 12 on new plan.
    assert pipe._convert_step(25, old_two, new_two) == (12, 0, 2)


def test_legacy_checkpoint_infers_old_chunk_and_converts(tmp_path):
    old_pipe = _pipeline(tmp_path / 'old', global_batch_tokens=27)
    old_plan = old_pipe._build_plan()
    assert old_plan.stages[0].chunk_len == 27
    new_pipe = _pipeline(tmp_path / 'new', global_batch_tokens=64)
    new_plan = new_pipe._build_plan()
    new_pipe._plan = new_plan
    old_steps = old_plan.total_steps
    new_pipe.state.global_step = old_steps // 2

    payload = {
        'schedulers': {'backbone': {
            'total_steps': old_steps, 'last_epoch': old_steps // 2,
            'base_lrs': [1e-3], '_step_count': old_steps // 2 + 1,
        }},
    }
    conv = new_pipe._resume_conversion(payload)
    assert conv is not None
    assert conv['old_stages'][0]['chunk_len'] == 27
    expected_step = (old_steps // 2 * 27) // new_plan.stages[0].chunk_len
    assert conv['new_step'] == expected_step
    assert conv['new_stage_idx'] == 0

    sched_state = new_pipe._convert_scheduler_state(payload['schedulers']['backbone'], conv)
    assert sched_state['last_epoch'] == expected_step
    assert sched_state['_step_count'] == expected_step + 1


def test_runner_state_keeps_consistent_stream_and_drops_stale():
    pipe = PretrainPipeline.__new__(PretrainPipeline)
    old_stages = [{'seq_len': 8, 'chunk_len': 27, 'steps': 1000}]
    new_stages = [{'seq_len': 8, 'chunk_len': 63, 'steps': 500}]
    conv = {
        'old_stages': old_stages, 'new_stages': new_stages,
        'old_step': 300, 'new_step': 128, 'new_stage_idx': 0, 'new_within': 128,
    }
    consistent = {
        'current_stage_idx': 0, 'step_within_stage': 300,
        'stream_state': {'token_buffer': [], 'upstream_offset': 1},
    }
    out = pipe._convert_runner_state(consistent, conv)
    assert out['step_within_stage'] == 128
    assert out['stream_state'] == consistent['stream_state']

    stale = {
        'current_stage_idx': 0, 'step_within_stage': 7,
        'stream_state': {'token_buffer': [], 'upstream_offset': 1},
    }
    out = pipe._convert_runner_state(stale, conv)
    assert out['step_within_stage'] == 128
    assert 'stream_state' not in out


def test_same_plan_has_no_conversion(tmp_path):
    pipe = _pipeline(tmp_path, global_batch_tokens=64)
    pipe._plan = pipe._build_plan()
    payload = {'plan': pipe._plan_metadata(), 'schedulers': {}}
    assert pipe._resume_conversion(payload) is None
    assert pipe._plan_metadata()['stages'][0]['chunk_len'] == 63
    assert pipe._plan_metadata()['total_steps'] == pipe._plan.total_steps


def test_changed_budget_same_chunk_wrapper_maps_tokens(tmp_path):
    pipe = _pipeline(tmp_path, global_batch_tokens=64, step_mode='overfit')
    pipe._plan = pipe._build_plan()
    old_meta = pipe._plan_metadata()
    old_meta['total_tokens'] = old_meta['total_tokens'] // 2
    old_meta['stages'][0]['tokens'] = old_meta['total_tokens']
    old_meta['stages'][0]['steps'] //= 2
    old_meta['total_steps'] = old_meta['stages'][0]['steps']
    pipe.state.global_step = old_meta['total_steps']
    conv = pipe._resume_conversion({'plan': old_meta, 'schedulers': {}})
    assert conv is not None
    # Token progress is preserved: half the plan tokens, at the same chunk size.
    assert conv['new_step'] == old_meta['total_steps']
