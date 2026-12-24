'''Regression tests for data-side performance optimizations.

Covers ChunkedTokenStream compact buffering, rank sharding helpers (lazy map-style
view and non-copying list shard), vectorized Session.to_tensors, CodonSFT batch
LRU cache, TextFileDataset token LRU cache and the PackedTokenizer message cache.
'''
import json
import os
import sys

import pytest
import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'test'))

from test_embodied_template import build_tokenizer  # noqa: E402

from codon.data.chunked import ChunkedTokenStream  # noqa: E402
from codon.data.sft import CodonSFT  # noqa: E402
from codon.data.text import TextFileDataset  # noqa: E402
from codon.distributed import shard_by_rank  # noqa: E402
from codon.pipeline.sft import SFTPipeline, _LazyRankShard  # noqa: E402
from codon.utils.session import Session  # noqa: E402


def _chunks_to_tokens(chunks, batch_size):
    tokens = []
    for inputs, labels in chunks:
        assert inputs.shape == labels.shape
        for row in range(batch_size):
            tokens.extend(int(x) for x in inputs[row].tolist())
            tokens.append(int(labels[row, -1]))
    return tokens


def test_chunked_stream_accepts_mixed_records_and_roundtrips_state():
    records = [
        [1, 2, 3, 4],
        {'input_ids': torch.tensor([5, 6])},
        (7, 8),
        [9],
    ]
    expected = []
    for r in records:
        ids = r['input_ids'].tolist() if isinstance(r, dict) else list(r)
        expected.extend(ids)
        expected.append(99)

    stream = ChunkedTokenStream(records, chunk_len=2 * 4, batch_size=2, seq_len=3, eos_token_id=99)
    chunks = list(stream.iter_from(0))
    got = _chunks_to_tokens(chunks, 2)
    consumed = len(got)
    assert got == expected[:consumed]
    state = stream.state_dict()
    assert state['token_buffer'] == expected[consumed:]
    assert isinstance(state['token_buffer'], list)
    assert isinstance(stream._token_buffer, object) and not isinstance(stream._token_buffer, list)

    restored = ChunkedTokenStream(records, chunk_len=2 * 4, batch_size=2, seq_len=3, eos_token_id=99)
    restored.load_state_dict(state)
    rest = _chunks_to_tokens(list(restored.iter_from(0)), 2)
    assert rest == expected[consumed:consumed + len(rest)]
    assert restored.state_dict()['token_buffer'] == expected[consumed + len(rest):]


def test_chunked_stream_rank_sharding_only_consumes_owned_records():
    records = [[1, 2], [3, 4, 5], [6], [7, 8, 9]]
    rank, world = 1, 2
    expected = []
    for i, r in enumerate(records):
        if i % world == rank:
            expected.extend(r)
            expected.append(99)

    stream = ChunkedTokenStream(
        records, chunk_len=2 * 4, batch_size=2, seq_len=3, eos_token_id=99,
        rank=rank, world_size=world,
    )
    got = _chunks_to_tokens(list(stream.iter_from(0)), 2)
    assert got == expected[:len(got)]
    assert stream.state_dict()['token_buffer'] == expected[len(got):]


def test_shard_by_rank_does_not_copy_or_mutate_list():
    items = list(range(7))
    assert shard_by_rank(items, 0, 1) is items
    assert shard_by_rank(items, 1, 2) == [1, 3, 5]
    assert items == list(range(7))
    assert shard_by_rank(items, 1, 3, pad=True) == [1, 4, 1]
    assert shard_by_rank((1, 2, 3), 0, 2) == [1, 3]


def test_lazy_rank_shard_matches_eager_and_is_lazy():
    class _CountingDataset:
        def __init__(self, n):
            self.data = list(range(n))
            self.calls = []

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            self.calls.append(i)
            return self.data[i]

    ds = _CountingDataset(7)
    lazy = _LazyRankShard(ds, 1, 3, pad=False)
    assert len(lazy) == 2 and ds.calls == []
    assert lazy[0] == 1 and lazy[1] == 4 and lazy[-1] == 4
    assert ds.calls == [1, 4, 4]
    assert list(lazy) == shard_by_rank(ds.data, 1, 3)
    with pytest.raises(IndexError):
        lazy[5]

    padded = _LazyRankShard(ds, 1, 3, pad=True)
    assert len(padded) == 3 and list(padded) == [1, 4, 1]

    eager = _CountingDataset(6)
    sharded = SFTPipeline._shard_stage_dataset(eager, 0, 2, pad=False)
    assert isinstance(sharded, _LazyRankShard) and eager.calls == [] and len(sharded) == 3
    assert list(sharded) == [0, 2, 4]
    assert SFTPipeline._shard_stage_dataset(eager, 0, 1) is eager
    assert SFTPipeline._shard_stage_dataset([1, 2, 3, 4], 1, 2) == [2, 4]


def test_session_to_tensors_vectorized_matches_expected():
    tok = build_tokenizer()
    s = Session(tok)
    s.add_message({'role': 'user', 'content': 'hello world'})
    s.add_message({'role': 'model', 'content': 'hello world'})
    s.messages[0].ignore_mask = [True] * len(s.messages[0].ids)

    ids = [i for m in s.messages for i in m.ids]
    masked = [bool(x) for m in s.messages for x in m.ignore_mask]
    pad_to = len(ids) + 3
    out = s.to_tensors(pad_to=pad_to)

    expected_labels = [-100 if m else t for t, m in zip(ids, masked)]
    pad_id = s._ids.get('pad') or 0
    expected_ids = ids + [pad_id] * 3
    expected_labels = expected_labels + [-100] * 3
    expected_attn = [1] * len(ids) + [0] * 3

    assert out['input_ids'].tolist() == expected_ids
    assert out['labels'].tolist() == expected_labels
    assert out['attention_mask'].tolist() == expected_attn
    for key in (
        'image_patch_indices', 'audio_patch_indices', 'action_patch_indices',
        'proprio_patch_indices', 'tactile_patch_indices',
    ):
        assert out[key].dtype == torch.long and out[key].numel() == 0
    assert isinstance(out['images'], list) and isinstance(out['actions'], list)


def test_sft_batch_cache_hits_budget_and_clear(tmp_path):
    tok = build_tokenizer()
    rows = [
        {'messages': [
            {'role': 'system', 'content': 'hello world'},
            {'role': 'user', 'content': 'hello world'},
            {'role': 'assistant', 'content': 'hello world'},
        ]}
        for _ in range(4)
    ]
    (tmp_path / 'train.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8'
    )
    kwargs = dict(pad_length=128, batch_size=2, merge_turns=False,
                  two_turn_prob=0.0, three_turn_prob=0.0)

    ds = CodonSFT(str(tmp_path), tok, **kwargs)
    assert len(ds) >= 1
    uncached = CodonSFT(str(tmp_path), tok, cache_bytes=0, **kwargs)
    out1 = ds[0]
    out2 = ds[0]
    assert out1 is not out2
    assert all(torch.equal(out1[k], out2[k]) for k in out1 if torch.is_tensor(out1[k]))
    for key in out1:
        if torch.is_tensor(out1[key]):
            assert torch.equal(out1[key], uncached[0][key])
    assert list(ds._batch_cache.keys()) == [0] and ds._batch_cache_used > 0
    assert len(uncached._batch_cache) == 0

    size = ds._batch_cache_used
    exact = CodonSFT(str(tmp_path), tok, cache_bytes=size, **kwargs)
    exact[0]
    if len(ds) > 1:
        exact[1]
        assert len(exact._batch_cache) <= 1 and 1 in exact._batch_cache

    too_small = CodonSFT(str(tmp_path), tok, cache_bytes=1, **kwargs)
    too_small[0]
    assert len(too_small._batch_cache) == 0

    ds.clear_cache()
    assert len(ds._batch_cache) == 0 and ds._batch_cache_used == 0


def test_text_file_dataset_token_cache_hit_disable_and_state(tmp_path):
    tok = build_tokenizer()
    (tmp_path / 'a.txt').write_text('hello world hello world', encoding='utf-8')
    (tmp_path / 'b.txt').write_text('world hello', encoding='utf-8')

    ds = TextFileDataset(str(tmp_path), tokenizer=tok, seq_len=2, drop_last=False)
    assert len(ds) == 2
    first = ds[0]
    second = ds[0]
    assert first is second
    assert len(ds._token_cache) == 1 and ds._token_cache_used > 0

    disabled = TextFileDataset(
        str(tmp_path), tokenizer=tok, seq_len=2, drop_last=False, token_cache_bytes=0
    )
    assert disabled[0] == first and disabled[0] is not disabled[0]
    assert len(disabled._token_cache) == 0

    state = ds.state_dict()
    assert state['token_cache_bytes'] == 64 * 1024 * 1024
    state['token_cache_bytes'] = 0
    ds.load_state_dict(state)
    assert ds.token_cache_bytes == 0 and len(ds._token_cache) == 0


def test_text_file_dataset_reads_parquet_shards_dir(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for name, values in (('a.parquet', ['alpha', 'beta']), ('b.parquet', ['gamma'])):
        pq.write_table(pa.table({'content': values}), tmp_path / name)

    ds = TextFileDataset(str(tmp_path))
    assert len(ds) == 3
    assert [ds[i] for i in range(3)] == ['alpha', 'beta', 'gamma']

    reloaded = TextFileDataset(str(tmp_path))
    reloaded.load_state_dict(ds.state_dict())
    assert len(reloaded) == 3
    assert reloaded[2] == 'gamma'


def test_tokenizer_message_cache_consistency_and_invalidation():
    tok = build_tokenizer()
    msg = [{'role': 'user', 'content': 'hello world'}]
    first = tok.apply_chat_template(msg, add_generation_prompt=False)
    assert len(tok._message_cache) == 1
    second = tok.apply_chat_template(msg, add_generation_prompt=False)
    assert second == first and second is not first
    first.append(99999)
    assert tok.apply_chat_template(msg, add_generation_prompt=False) == second

    tok.apply_chat_template(msg, add_generation_prompt=True)
    assert len(tok._message_cache) == 2

    before = len(tok._message_cache)
    tok.apply_chat_template(
        [{'role': 'user', 'content': 'hello'}, {'role': 'model', 'content': 'world'}],
        add_generation_prompt=False,
    )
    tok.apply_chat_template(
        [{'role': 'user', 'content': [{'type': 'text', 'text': 'hello'}]}],
        add_generation_prompt=False,
    )
    assert len(tok._message_cache) == before

    tok.set_chat_template(tok.template)
    assert len(tok._message_cache) == 0

    tok.apply_chat_template(msg, add_generation_prompt=False)
    assert len(tok._message_cache) == 1
    old_rules = dict(tok.safe_rules)
    tok.safe_rules = {}
    tok.apply_chat_template(msg, add_generation_prompt=False)
    assert len(tok._message_cache) == 2
    tok.safe_rules = old_rules

    tok._message_cache_limit = 2
    for content in ('hello', 'world', 'hello world'):
        tok.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=False)
    assert len(tok._message_cache) <= 2
