'''Train a byte-level BPE tokenizer that matches codon.res.

The corpus is read through ``codon.data`` datasets:
- a directory of ``.txt`` files -> ``TextFileDataset`` (recursive),
- ``.jsonl`` / ``.csv`` / ``.parquet`` -> ``FlatDataset`` + ``FlatColumnDataset``,
- an explicit text file or glob -> a small ``CodonDataset`` over those files.

Special tokens, the safe-escape token and the chat template all come from
``codon.res`` so the resulting ``.ctok`` tokenizer package can be loaded directly by
``PackedTokenizer`` and used with the codon session/generation pipeline.

Examples:
    python start/train_tokenizer.py --input data/corpus_dir/
    python start/train_tokenizer.py --input data/train.jsonl --text-field text
    python start/train_tokenizer.py --input data/train.parquet --vocab-size 16064
    python start/train_tokenizer.py --input corpus.txt --output start/tokenizer.ctok
    python start/train_tokenizer.py --input data/*.txt --vocab-size 16064 --epochs 2
'''
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

# Allow running this file directly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codon.data import CodonDataset, FlatColumnDataset, FlatDataset
from codon.data.text import TextFileDataset
from codon.res import LM
from codon.utils.tokens import PackedTokenizer, create_tokenizer_trainer


UNK_TOKEN = '<|unk|>'
PAD_TOKEN = '<|pad|>'
EOS_TOKEN = '<|im_end|>'
SAFE_ESCAPE = '<|safe_escape|>'
STRUCTURED_SUFFIXES = {'.jsonl', '.csv', '.parquet'}
TEXT_FIELD_CANDIDATES = ('text', 'content')


class TextFilesDataset(CodonDataset):
    '''CodonDataset over an explicit list of plain-text files.'''

    def __init__(self, files: list[Path], encoding: str = 'utf-8'):
        self.files = list(files)
        self.encoding = encoding

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> str:
        path = self.files[idx]
        with path.open('r', encoding=self.encoding, errors='replace') as handle:
            return handle.read()


def open_flat_column(
    path: Path,
    text_field: str | None,
    exclude: dict[str, list[str]] | None = None,
) -> FlatColumnDataset:
    flat = FlatDataset(str(path), exclude=exclude)
    fields = flat.fields
    if text_field is None:
        text_field = next((name for name in TEXT_FIELD_CANDIDATES if name in fields), None)
        if text_field is None:
            raise ValueError(
                f'{path}: cannot auto-detect text column, available fields: {fields}; '
                f'pass --text-field'
            )
    if text_field not in fields:
        raise ValueError(f'{path}: column {text_field!r} not found, available fields: {fields}')
    return FlatColumnDataset(flat, text_field)


def collect_datasets(
    inputs: list[str],
    encoding: str,
    text_field: str | None,
    exclude: dict[str, list[str]] | None = None,
) -> list[CodonDataset]:
    '''Build codon.data datasets for files, structured files, directories and globs.'''
    datasets: list[CodonDataset] = []
    for item in inputs:
        path = Path(item)

        if path.is_dir():
            dataset: CodonDataset = TextFileDataset(str(path), recursive=True, encoding=encoding)
            if len(dataset) == 0:
                raise FileNotFoundError(f'No .txt files found under directory: {item!r}')
        elif path.is_file() and path.suffix.lower() in STRUCTURED_SUFFIXES:
            dataset = open_flat_column(path, text_field, exclude)
        elif glob.has_magic(item):
            files = sorted(Path(p) for p in glob.glob(item, recursive=True) if Path(p).is_file())
            if not files:
                raise FileNotFoundError(f'No corpus files matched pattern: {item!r}')
            structured = [p for p in files if p.suffix.lower() in STRUCTURED_SUFFIXES]
            if structured:
                datasets.extend(
                    open_flat_column(p, text_field, exclude) for p in structured)
            text_files = [p for p in files if p not in structured]
            if text_files:
                datasets.append(TextFilesDataset(text_files, encoding=encoding))
            continue
        elif path.is_file():
            dataset = TextFilesDataset([path], encoding=encoding)
        else:
            raise FileNotFoundError(f'Corpus input not found: {item!r}')

        if len(dataset) == 0:
            raise ValueError(f'Dataset is empty: {item!r}')
        datasets.append(dataset)
    return datasets


def iter_texts(datasets: list[CodonDataset], epochs: int):
    for _ in range(epochs):
        for dataset in datasets:
            for idx in range(len(dataset)):
                text = dataset[idx]
                if isinstance(text, str) and text.strip():
                    yield text


def build_tokenizer(datasets: list[CodonDataset], vocab_size: int, epochs: int) -> PackedTokenizer:
    trainer = create_tokenizer_trainer(
        unk_token=UNK_TOKEN,
        vocab_size=vocab_size,
        special_tokens=list(LM['spec_token']),
    )
    trainer.train_from_iterator(iter_texts(datasets, epochs))

    # codon.res defines <|safe_escape|> as the escape token, not PackedTokenizer's
    # default '[unused_42]', so pass it explicitly and set config before rebuilding
    # the fast tokenizer (set_chat_template triggers that rebuild).
    tokenizer = PackedTokenizer(trainer.tokenizer, safe_escape=SAFE_ESCAPE)
    tokenizer.config.update(
        unk_token=UNK_TOKEN,
        pad_token=PAD_TOKEN,
        eos_token=EOS_TOKEN,
    )
    template_path = Path(LM['jinja'])
    tokenizer.set_chat_template(template_path.read_text(encoding='utf-8'))
    return tokenizer


def main() -> None:
    def exclude_pair(text: str) -> tuple[str, str]:
        if '=' not in text:
            raise argparse.ArgumentTypeError(f'expected FIELD=VALUE, got {text!r}')
        field, value = text.split('=', 1)
        if not field:
            raise argparse.ArgumentTypeError(f'empty field name in {text!r}')
        return field, value

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-i', '--input', nargs='+', required=True,
                        help='Corpus: directory of .txt, .jsonl/.csv/.parquet files, text files or glob patterns.')
    parser.add_argument('-o', '--output', default=None,
                        help='Output .ctok path (default: start/tokenizer.ctok next to this script).')
    parser.add_argument('--text-field', default=None,
                        help='Text column for jsonl/csv/parquet (default: auto-detect "text" or "content").')
    parser.add_argument('--exclude', action='append', default=[], type=exclude_pair,
                        metavar='FIELD=VALUE',
                        help='exclude structured rows whose FIELD equals VALUE '
                             '(repeatable, optional); '
                             'does not apply to plain .txt inputs')
    parser.add_argument('--vocab-size', type=int, default=16064)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--encoding', default='utf-8')
    args = parser.parse_args()

    for token in (UNK_TOKEN, PAD_TOKEN, EOS_TOKEN, SAFE_ESCAPE):
        if token not in LM['spec_token']:
            raise ValueError(f'codon.res spec_token is missing {token!r}')

    exclude: dict[str, list[str]] = {}
    for field, value in args.exclude:
        exclude.setdefault(field, []).append(value)
    datasets = collect_datasets(args.input, args.encoding, args.text_field,
                                exclude or None)
    output = Path(args.output) if args.output else Path(__file__).resolve().parent / 'tokenizer.ctok'

    tokenizer = build_tokenizer(datasets, args.vocab_size, args.epochs)
    tokenizer.save(str(output))

    reloaded = PackedTokenizer(str(output), safe_escape=SAFE_ESCAPE)
    assert reloaded.vocab_size == tokenizer.vocab_size
    assert reloaded.template == tokenizer.template
    assert reloaded.token_eos == EOS_TOKEN
    assert reloaded.token_pad == PAD_TOKEN

    sample_ids = reloaded.encode('Hello, 你好! <|im_start|>')
    chat_ids = reloaded.apply_chat_template(
        [{'role': 'user', 'content': '你好'}],
        add_generation_prompt=True,
    )

    print('datasets:')
    for dataset in datasets:
        print(f'  {type(dataset).__name__:<16} rows={len(dataset)}')
    print(f'vocab:     {reloaded.vocab_size}')
    print(f'output:    {output}')
    print(f'encode:    {sample_ids}')
    print(f'chat ids:  {chat_ids[:16]}{" ..." if len(chat_ids) > 16 else ""} ({len(chat_ids)} tokens)')
    print(f'eos/pad:   {reloaded.token_eos} / {reloaded.token_pad}')
    print(f'template:  {LM["jinja"]}')


if __name__ == '__main__':
    main()
