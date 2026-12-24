"""Text cleaning for the TinyCorpus dataset.

The TinyCorpus parquet shards contain raw ``content`` with two recurring issues:

* HTML entities (``&apos;``, ``&quot;`` ...) left in the text;
* the WMT subset is Moses-tokenized: English words are separated from
  punctuation and Chinese characters are word-segmented and rejoined with
  spaces (``表演的 压轴戏 是 ...``).

``clean_tiny_corpus`` restores both in six steps: HTML entity decoding,
Unicode-space normalisation, English detokenisation, CJK dash normalisation,
removal of spaces between CJK characters, and collapsing of space runs.

``TextFileDataset`` and ``FlatDataset`` auto-detect TinyCorpus (by path name or
by its ``uid / content / lang / source`` schema) and apply this cleaning when
reading text, so no offline rewrite script or WMT row exclusion is required.
"""
from __future__ import annotations

import html
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Dict, Optional


#: Explicit dataset types accepted by the datasets.
DATASET_TYPES = ('none', 'tiny_corpus')
#: Dataset types accepted at construction time; ``auto`` detects TinyCorpus.
AUTO_DATASET_TYPES = ('auto', 'none', 'tiny_corpus')
#: Values of ``clean_tiny_corpus(dash_scope=...)``.
DASH_SCOPES = ('cjk', 'row', 'none')
#: Columns that carry body text in TinyCorpus and are cleaned on read.
TEXT_COLUMNS = ('content',)
#: Default switches for ``clean_tiny_corpus``.
DEFAULT_CLEAN_KWARGS: Dict[str, Any] = {
    'unescape': True,
    'detokenize': True,
    'dash_scope': 'cjk',
}

#: CJK ideographs (basic block + extensions A/B + compatibility block).
_CJK = r'\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ffff'
#: CJK punctuation and full-width symbols (the ranges below).
_CJK_PUNCT = (r'\u3000-\u303f'
              r'\uff01-\uff0f'
              r'\uff1a-\uff20'
              r'\uff3b-\uff40'
              r'\uff5b-\uff65')
_CJK_CLASS = f'[{_CJK}{_CJK_PUNCT}]'
#: A space between two CJK characters (punctuation included).
_CJK_SPACE = re.compile(
    rf'(?<={_CJK_CLASS})[ \t\u3000]+(?={_CJK_CLASS})'
)
#: Shape of an HTML escape entity; unknown ones are deleted afterwards.
_HTML_ENTITY = re.compile(
    r'&(?:[a-zA-Z][a-zA-Z0-9]{1,31}|#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6});'
)
#: Unicode spaces (nbsp / ideographic space / narrow space ...).
_UNICODE_SPACE = re.compile(r'[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]')
#: Runs of spaces / tabs left behind by entity decoding and detokenisation.
_SPACE_RUN = re.compile(r'[ \t\f\v]{2,}')

#: Space + closing punctuation -> glue back: ``no ,`` -> ``no,``.
_DETOK_BEFORE = re.compile(r'[ \t]+([,\.!?;:%\)\]\}…])')
#: Opening bracket + space -> glue back: ``( 1`` -> ``(1)``.
_DETOK_AFTER = re.compile(r'([\(\[\{])[ \t]+')
#: Space + contraction suffix -> glue back: ``it 's`` -> ``it's``.
_CONTRACTION = re.compile(r"[ \t]+('(?:s|t|m|re|ve|ll|d)\b|n't\b)", re.IGNORECASE)
#: Moses' hyphen escape: ``fast @-@ acting`` -> ``fast-acting``.
_MOSES_HYPHEN = re.compile(r'[ \t]*@-@[ \t]*')

#: A run of dashes: ``--`` / ``---`` or spaced ``- -`` / ``- - -``.
_DASH_RUN = r'(?:-{2,}|-+(?:[ \t]+-+)+)'
#: A dash run next to CJK becomes the CJK dash ``——``.
_CJK_DASH = re.compile(
    rf'(?:(?<={_CJK_CLASS})[ \t]*{_DASH_RUN}[ \t]*(?={_CJK_CLASS})'
    rf'|(?<={_CJK_CLASS})[ \t]*{_DASH_RUN}'
    rf'|[ \t]*{_DASH_RUN}[ \t]*(?={_CJK_CLASS}))'
)
#: Used by ``dash_scope='row'``.
_ANY_DASH = re.compile(_DASH_RUN)
#: Tests whether "this line contains CJK".
_HAS_CJK = re.compile(f'[{_CJK}]')


def detokenize_english(text: str) -> str:
    '''Glue Moses-tokenized English back together.

    * ``it 's`` / ``do n't`` / ``I 'm`` -> ``it's`` / ``don't`` / ``I'm``;
    * space + closing punctuation -> glued back (``, . ! ? ; : % ) ] }``);
    * opening bracket + space -> glued back (``( [ {``);
    * ``@-@`` -> ``-`` (Moses' hyphen escape).

    Spaces inside or outside quotes, and spaced hyphens such as ``2 - 7``, are
    deliberately left alone.
    '''
    if not text:
        return text
    text = _MOSES_HYPHEN.sub('-', text)
    text = _CONTRACTION.sub(r'\1', text)
    text = _DETOK_BEFORE.sub(r'\1', text)
    text = _DETOK_AFTER.sub(r'\1', text)
    return text


def clean_tiny_corpus(
    text: str,
    unescape: bool = True,
    detokenize: bool = True,
    dash_scope: str = 'cjk',
) -> str:
    '''Clean one TinyCorpus body-text string.

    Args:
        text (str): The text to clean.
        unescape (bool): Restore HTML entities instead of deleting all of them.
        detokenize (bool): Apply the English detokenisation rules.
        dash_scope (str): Dash rule, one of ``DASH_SCOPES``.

    Returns:
        str: The cleaned text.

    Raises:
        ValueError: If ``dash_scope`` is not one of ``DASH_SCOPES``.
    '''
    if not text:
        return text
    if dash_scope not in DASH_SCOPES:
        raise ValueError(
            f'dash_scope must be one of {DASH_SCOPES}, got {dash_scope!r}.')

    if unescape:
        for _ in range(2):
            decoded = html.unescape(text)
            if decoded == text:
                break
            text = decoded
    text = _HTML_ENTITY.sub('', text)
    text = _UNICODE_SPACE.sub(' ', text)
    if detokenize:
        text = detokenize_english(text)

    if dash_scope == 'cjk':
        text = _CJK_DASH.sub('——', text)
    elif dash_scope == 'row':
        if _HAS_CJK.search(text):
            text = _ANY_DASH.sub('——', text)

    text = _CJK_SPACE.sub('', text)
    text = _SPACE_RUN.sub(' ', text)
    return text


def clean_content(
    text: str,
    dataset_type: str = 'none',
    **clean_kwargs: Any,
) -> str:
    '''Clean one text value according to ``dataset_type``.

    Args:
        text (str): The text to clean.
        dataset_type (str): ``'none'`` keeps the text as it is,
            ``'tiny_corpus'`` runs :func:`clean_tiny_corpus`.
        **clean_kwargs: Forwarded to :func:`clean_tiny_corpus`.

    Raises:
        ValueError: If ``dataset_type`` is not one of ``DATASET_TYPES``.
    '''
    if dataset_type == 'none':
        return text
    if dataset_type == 'tiny_corpus':
        return clean_tiny_corpus(text, **clean_kwargs)
    raise ValueError(
        f'dataset_type must be one of {DATASET_TYPES}, got {dataset_type!r}.')


def normalize_dataset_type(dataset_type: Optional[str] = 'auto') -> str:
    '''Validate a dataset type; ``None`` is treated as ``'auto'``.'''
    value = 'auto' if dataset_type is None else str(dataset_type).strip().lower()
    if value not in AUTO_DATASET_TYPES:
        raise ValueError(
            f"dataset_type must be one of {AUTO_DATASET_TYPES}, got {dataset_type!r}.")
    return value


def normalize_clean_kwargs(clean_kwargs: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    '''Validate the optional keyword overrides for :func:`clean_tiny_corpus`.'''
    if clean_kwargs is None:
        return {}
    if not isinstance(clean_kwargs, Mapping):
        raise TypeError(
            f'clean_kwargs must be a mapping, got {type(clean_kwargs).__name__}.')
    unknown = sorted(set(clean_kwargs) - set(DEFAULT_CLEAN_KWARGS))
    if unknown:
        raise ValueError(
            f"unknown clean_kwargs {unknown}; supported: {sorted(DEFAULT_CLEAN_KWARGS)}.")
    kwargs = dict(clean_kwargs)
    dash_scope = kwargs.get('dash_scope', DEFAULT_CLEAN_KWARGS['dash_scope'])
    if dash_scope not in DASH_SCOPES:
        raise ValueError(
            f'dash_scope must be one of {DASH_SCOPES}, got {dash_scope!r}.')
    return kwargs


def detect_dataset_type(
    path: Optional[str] = None,
    fields: Optional[Sequence[str]] = None,
) -> str:
    '''Detect whether a source looks like TinyCorpus.

    Detection is intentionally conservative: the path (its own name or its
    parent directory) must contain ``tinycorpus`` after ignoring separators and
    case, or the Parquet/table schema must contain all four TinyCorpus columns
    ``uid / content / lang / source``.
    '''
    if path:
        normalized = os.path.normpath(path)
        names = [
            os.path.basename(normalized),
            os.path.basename(os.path.dirname(normalized)),
        ]
        for name in names:
            compact = re.sub(r'[^a-z0-9]', '', name.lower())
            if 'tinycorpus' in compact:
                return 'tiny_corpus'
    if fields:
        columns = {str(name).lower() for name in fields}
        if {'uid', 'content', 'lang', 'source'} <= columns:
            return 'tiny_corpus'
    return 'none'


def resolve_dataset_type(
    dataset_type: Optional[str],
    path: Optional[str] = None,
    fields: Optional[Sequence[str]] = None,
) -> str:
    '''Validate ``dataset_type`` and resolve ``'auto'`` via :func:`detect_dataset_type`.'''
    value = normalize_dataset_type(dataset_type)
    if value == 'auto':
        return detect_dataset_type(path, fields)
    return value
