"""Tests for TinyCorpus text cleaning and auto-detection in codon.data."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from codon.data import (
    FlatColumnDataset, FlatDataset, TextFileDataset,
    clean_tiny_corpus, detect_dataset_type, detokenize_english,
)


#: A WMT row: Chinese side is word-segmented with spaces, English is Moses-tokenized.
WMT_ROW = (
    '表演的 压轴戏 是 闹剧版 《天鹅湖》 ， 男女 小 人们 身着 粉红色的 芭蕾舞 裙 '
    '扮演 小天鹅 。 the centerpiece of the show is a farcical rendition of Swan Lake '
    'in which male and female performers dance in pink tutus and imitate swans .'
)
WMT_CLEAN = (
    '表演的压轴戏是闹剧版《天鹅湖》，男女小人们身着粉红色的芭蕾舞裙扮演小天鹅。 '
    'the centerpiece of the show is a farcical rendition of Swan Lake in which '
    'male and female performers dance in pink tutus and imitate swans.'
)

TINYCORPUS_COLUMNS = {
    'uid': ['1', '2'],
    'content': [WMT_ROW, WMT_ROW],
    'lang': ['zh2en', 'zh2en'],
    'source': ['wmt', 'wmt'],
}


def _write_parquet(path, rows=TINYCORPUS_COLUMNS):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), path)
    return path


def test_clean_tiny_corpus_rules():
    assert clean_tiny_corpus(WMT_ROW) == WMT_CLEAN
    assert clean_tiny_corpus('中文 English 混排 文本') == '中文 English 混排文本'
    assert clean_tiny_corpus('结束 ， 下一句') == '结束，下一句'
    assert clean_tiny_corpus('a  b   c') == 'a b c'
    assert clean_tiny_corpus('他说&quot;你好&quot;') == '他说"你好"'
    assert clean_tiny_corpus('citation &#91;12&#93;') == 'citation [12]'
    assert clean_tiny_corpus('AT&amp;T 与 R&amp;D') == 'AT&T 与 R&D'
    assert clean_tiny_corpus('a &foo; b') == 'a b'
    assert clean_tiny_corpus('no , there &apos;s too much sonic .') == \
        "no, there's too much sonic."
    assert clean_tiny_corpus("do n't go") == "don't go"
    assert clean_tiny_corpus('( 1 ) [ 2 ] { 3 }') == '(1) [2] {3}'
    assert clean_tiny_corpus('fast @-@ acting sugar') == 'fast-acting sugar'
    assert clean_tiny_corpus('said " hello " to me') == 'said " hello " to me'
    assert clean_tiny_corpus('中文--中文') == '中文——中文'
    assert clean_tiny_corpus('很 精彩 - - 我只 对 她的 技巧') == '很精彩——我只对她的技巧'
    assert clean_tiny_corpus('soft--gluon resummation') == 'soft--gluon resummation'
    assert clean_tiny_corpus('中文 -- 中文', dash_scope='none') == '中文 -- 中文'
    assert clean_tiny_corpus('中文 person -- Dewi', dash_scope='row') == \
        '中文 person —— Dewi'
    assert clean_tiny_corpus('他说&quot;你好&quot;', unescape=False) == '他说你好'
    assert detokenize_english("I 'm here") == "I'm here"
    with pytest.raises(ValueError, match='dash_scope'):
        clean_tiny_corpus('中文 -- 中文', dash_scope='nope')


def test_detect_dataset_type():
    assert detect_dataset_type('D:/Datasets/TinyCorpus') == 'tiny_corpus'
    assert detect_dataset_type('D:/Datasets/tiny_corpus_fixed/part-000.parquet') == \
        'tiny_corpus'
    assert detect_dataset_type('D:/data/corpus.parquet', list(TINYCORPUS_COLUMNS)) == \
        'tiny_corpus'
    assert detect_dataset_type('D:/data/corpus.parquet', ['content', 'lang']) == 'none'


def test_text_dataset_auto_cleans_by_schema(tmp_path):
    path = _write_parquet(tmp_path / 'shards' / 'part-000.parquet')

    auto = TextFileDataset(str(path))
    assert auto.dataset_type == 'tiny_corpus'
    assert auto[0] == WMT_CLEAN

    preloaded = TextFileDataset(str(path), lazy_mode=False)
    assert preloaded.dataset_type == 'tiny_corpus'
    assert preloaded[0] == WMT_CLEAN

    raw = TextFileDataset(str(path), dataset_type='none')
    assert raw.dataset_type == 'none'
    assert raw[0] == WMT_ROW


def test_text_dataset_auto_cleans_by_path(tmp_path):
    folder = tmp_path / 'TinyCorpus'
    path = _write_parquet(folder / 'part-000.parquet', {
        'content': [WMT_ROW], 'lang': ['zh2en'],
    })

    dataset = TextFileDataset(str(folder))
    assert dataset.dataset_type == 'tiny_corpus'
    assert [dataset[i] for i in range(len(dataset))] == [WMT_CLEAN]


def test_text_dataset_clean_disabled_for_regular_schema(tmp_path):
    path = _write_parquet(tmp_path / 'shards' / 'part-000.parquet', {
        'content': [WMT_ROW], 'lang': ['zh2en'],
    })
    dataset = TextFileDataset(str(path))
    assert dataset.dataset_type == 'none'
    assert dataset[0] == WMT_ROW


def test_text_dataset_state_roundtrip_and_validation(tmp_path):
    path = _write_parquet(tmp_path / 'shards' / 'part-000.parquet')
    dataset = TextFileDataset(str(path))
    state = dataset.state_dict()
    assert state['dataset_type'] == 'tiny_corpus'

    restored = TextFileDataset(str(path), dataset_type='none')
    restored.load_state_dict(state)
    assert restored.dataset_type == 'tiny_corpus'
    assert restored[0] == WMT_CLEAN

    with pytest.raises(ValueError, match='dataset_type'):
        TextFileDataset(str(path), dataset_type='nope')
    with pytest.raises(ValueError, match='dataset_type'):
        restored.load_state_dict(dict(state, dataset_type='whatever'))
    with pytest.raises(ValueError, match='dash_scope'):
        TextFileDataset(str(path), clean_kwargs={'dash_scope': 'nope'})


def test_flat_dataset_auto_cleans_columns(tmp_path):
    folder = tmp_path / 'TinyCorpus'
    parquet_path = _write_parquet(folder / 'part-000.parquet')
    jsonl_path = folder / 'part-000.jsonl'
    with open(jsonl_path, 'w', encoding='utf-8') as handle:
        for i in range(2):
            handle.write(json.dumps({
                'uid': str(i), 'content': WMT_ROW, 'lang': 'zh2en',
                'source': 'wmt',
            }, ensure_ascii=False) + '\n')

    for in_memory in (False, True):
        parquet_ds = FlatDataset(str(parquet_path), in_memory=in_memory)
        assert parquet_ds.dataset_type == 'tiny_corpus'
        assert parquet_ds[0]['content'] == WMT_CLEAN
        assert 'content' in parquet_ds[0]
        column = FlatColumnDataset(parquet_ds, 'content')
        assert column[0] == WMT_CLEAN

        jsonl_ds = FlatDataset(str(jsonl_path), in_memory=in_memory)
        assert jsonl_ds.dataset_type == 'tiny_corpus'
        assert jsonl_ds[0]['content'] == WMT_CLEAN
        assert FlatColumnDataset(jsonl_ds, 'content')[0] == WMT_CLEAN

        raw = FlatDataset(str(parquet_path), in_memory=in_memory, dataset_type='none')
        assert raw[0]['content'] == WMT_ROW


def test_flat_dataset_clean_kwargs(tmp_path):
    folder = tmp_path / 'TinyCorpus'
    path = _write_parquet(folder / 'part-000.parquet', {
        'uid': ['1'], 'content': ['no , there &apos;s'], 'lang': ['en'],
        'source': ['wmt'],
    })
    dataset = FlatDataset(str(path), clean_kwargs={'detokenize': False})
    assert dataset[0]['content'] == "no , there 's"
