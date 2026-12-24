import zipfile

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from codon.utils.tokens import PackedTokenizer


def _make_tokenizer() -> PackedTokenizer:
    raw = Tokenizer(WordLevel(vocab={'[unk]': 0, 'hello': 1, 'world': 2, '[unused_42]': 3}, unk_token='[unk]'))
    raw.pre_tokenizer = Whitespace()
    return PackedTokenizer(tokenizer=raw).set_chat_template('{{ messages[0].content }}')


def test_save_load_ctok_roundtrip(tmp_path):
    tokenizer = _make_tokenizer()
    path = tmp_path / 'tokenizer.ctok'
    tokenizer.save(str(path))

    assert zipfile.is_zipfile(path)
    loaded = PackedTokenizer(str(path))
    assert loaded.vocab_size == 4
    assert loaded.encode('hello world') == [1, 2]
    assert loaded.template == '{{ messages[0].content }}'


def test_save_appends_ctok_when_suffix_missing(tmp_path):
    path = tmp_path / 'tokenizer'
    _make_tokenizer().save(str(path))

    assert (tmp_path / 'tokenizer.ctok').is_file()
    assert not path.exists()
    assert PackedTokenizer(str(tmp_path / 'tokenizer.ctok')).encode('hello') == [1]


def test_load_legacy_zip_archive(tmp_path):
    path = tmp_path / 'tokenizer.zip'
    _make_tokenizer().save(str(path))

    assert PackedTokenizer(str(path)).encode('world') == [2]
