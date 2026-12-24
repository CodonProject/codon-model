"""Tests for row-level exclusion in Parquet/structured datasets."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from codon.data import FlatColumnDataset, FlatDataset, TextFileDataset
from codon.data.chunked import ChunkedTokenStream


ROWS = {
    'uid': ['1', '2', '3', '4'],
    'content': ['aaaa', 'bbbb', 'cccc', 'dddd'],
    'source': ['wmt', 'web', 'wmt', 'books'],
    'lang': ['en', 'zh', 'en', 'en'],
}


def _write_parquet(path, rows=ROWS):
    pq.write_table(pa.table(rows), path)


def _write_jsonl(path, rows=ROWS):
    with open(path, 'w', encoding='utf-8') as handle:
        for i in range(len(rows['content'])):
            row = {key: values[i] for key, values in rows.items()}
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


class _CharTokenizer:
    def encode(self, text, **kwargs):
        return [ord(ch) for ch in text]


def test_text_dataset_exclude_parquet_lazy_and_preload(tmp_path):
    path = tmp_path / 'corpus.parquet'
    _write_parquet(path)

    ds = TextFileDataset(str(path), exclude={'source': 'wmt'})
    assert len(ds) == 2
    assert [ds[i] for i in range(len(ds))] == ['bbbb', 'dddd']

    preloaded = TextFileDataset(str(path), exclude={'source': 'wmt'}, lazy_mode=False)
    assert len(preloaded) == 2
    assert [preloaded[i] for i in range(len(preloaded))] == ['bbbb', 'dddd']
    assert preloaded.data == ['bbbb', 'dddd']

    multi = TextFileDataset(str(path), exclude={'source': ['wmt', 'books']})
    assert len(multi) == 1
    assert multi[0] == 'bbbb'


def test_text_dataset_exclude_state_roundtrip(tmp_path):
    path = tmp_path / 'corpus.parquet'
    _write_parquet(path)

    ds = TextFileDataset(str(path), exclude={'source': 'wmt'})
    state = ds.state_dict()
    assert state['exclude'] == {'source': ['wmt']}

    other = TextFileDataset(str(path))
    assert len(other) == 4
    other.load_state_dict(state)
    assert len(other) == 2
    assert [other[i] for i in range(len(other))] == ['bbbb', 'dddd']


def test_text_dataset_exclude_requires_parquet(tmp_path):
    (tmp_path / 'a.txt').write_text('hello', encoding='utf-8')
    with pytest.raises(ValueError, match='only supported for Parquet'):
        TextFileDataset(str(tmp_path), exclude={'source': 'wmt'})


def test_text_dataset_unknown_exclude_field(tmp_path):
    path = tmp_path / 'corpus.parquet'
    _write_parquet(path)
    with pytest.raises(ValueError, match='available fields'):
        TextFileDataset(str(path), exclude={'missing': 'x'})


def test_flat_dataset_exclude_parquet_and_jsonl(tmp_path):
    parquet_path = tmp_path / 'corpus.parquet'
    _write_parquet(parquet_path)

    for in_memory in (False, True):
        ds = FlatDataset(str(parquet_path), in_memory=in_memory, exclude={'source': 'wmt'})
        assert len(ds) == 2
        assert [ds[i]['content'] for i in range(len(ds))] == ['bbbb', 'dddd']
        assert ds[0]['source'] == 'web'
        column = ds['content']
        assert isinstance(column, FlatColumnDataset)
        assert [column[i] for i in range(len(column))] == ['bbbb', 'dddd']

    # exclude flows through FlatColumnDataset(**kwargs) -> FlatDataset
    via_column = FlatColumnDataset(
        str(parquet_path), 'content', exclude={'source': 'wmt'})
    assert [via_column[i] for i in range(len(via_column))] == ['bbbb', 'dddd']

    jsonl_path = tmp_path / 'corpus.jsonl'
    _write_jsonl(jsonl_path)
    for in_memory in (False, True):
        ds = FlatDataset(str(jsonl_path), in_memory=in_memory, exclude={'source': 'wmt'})
        assert len(ds) == 2
        assert [ds[i]['content'] for i in range(len(ds))] == ['bbbb', 'dddd']


def test_flat_dataset_exclude_csv_in_memory(tmp_path):
    csv_path = tmp_path / 'corpus.csv'
    csv_path.write_text(
        'content,source\naaaa,wmt\nbbbb,web\ncccc,wmt\ndddd,books\n',
        encoding='utf-8',
    )
    ds = FlatDataset(str(csv_path), in_memory=True, exclude={'source': 'wmt'})
    assert [ds[i]['content'] for i in range(len(ds))] == ['bbbb', 'dddd']
    with pytest.raises(ValueError, match='lazy CSV'):
        FlatDataset(str(csv_path), exclude={'source': 'wmt'})


def test_flat_dataset_unknown_exclude_field(tmp_path):
    path = tmp_path / 'corpus.parquet'
    _write_parquet(path)
    with pytest.raises(ValueError, match='available fields'):
        FlatDataset(str(path), exclude={'missing': 'x'})


def test_exclude_reaches_chunked_stream(tmp_path):
    path = tmp_path / 'corpus.parquet'
    _write_parquet(path)
    ds = TextFileDataset(
        str(path),
        tokenizer=_CharTokenizer(),
        seq_len=4,
        drop_last=False,
        exclude={'source': 'wmt'},
    )
    stream = ChunkedTokenStream(
        data=ds, chunk_len=2 * (4 + 1), batch_size=2, seq_len=4, eos_token_id=0)
    chunks = list(stream.iter_from(0))
    assert len(chunks) == 1
    inputs, labels = chunks[0]
    assert inputs.tolist() == [[98, 98, 98, 98], [100, 100, 100, 100]]
    assert labels.tolist() == [[98, 98, 98, 0], [100, 100, 100, 0]]
