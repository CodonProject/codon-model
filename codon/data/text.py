import os
import random
import bisect
from collections import OrderedDict
from typing import List, Optional, Dict, Any, Union

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm   # progress bar

from codon.data.base import CodonDataset
from codon.utils.tokens import PackedTokenizer
from codon.data.rowfilter import (
    normalize_exclude, parquet_keep_indices, validate_exclude_fields,
)
from codon.data.tinycorpus import (
    clean_tiny_corpus, normalize_clean_kwargs, normalize_dataset_type,
    resolve_dataset_type,
)


class TextFileDataset(CodonDataset):
    """
    Map-style dataset that loads text from either:
        - A directory of .txt files (original behavior)
        - A .parquet file, or a directory of .parquet shards (lazy or preloaded)

    Args:
        root (str): Root directory to scan for .txt files, a directory of
            .parquet shards, OR a path to a .parquet file.
        recursive (bool): If True, scan subdirectories recursively (ignored for Parquet).
        encoding (str): File encoding to use when reading .txt files (ignored for Parquet).
        return_path (bool): If True, __getitem__ returns (path, content);
            for Parquet, path is "parquet_row_<idx>".
        tokenizer (Optional[PackedTokenizer]): Tokenizer to apply to file content.
            If None, raw text is returned.
        seq_len (Optional[int]): Length of each token segment. Required if tokenizer given.
        drop_last (bool): If True, discard the last segment if length < seq_len.
        segment (bool): If True (default), tokenized items are lists of
            ``seq_len`` segments. If False, each item is the full token id list
            of its document. Use False with :class:`ChunkedTokenStream` so EOS
            is appended once per document instead of once per segment, and the
            stream can pack across documents without artificial boundaries.
        shuffle (bool): If True, shuffle the file list at initialization (ignored for Parquet).
        seed (Optional[int]): Random seed for shuffling.
        cache_size (int): Number of row groups to keep in cache (for Parquet lazy mode only).
        lazy_mode (bool): If True (default), load data on demand.
            If False, preload all data at initialization (shows progress bar).
        token_cache_bytes (int): Approximate byte budget for caching tokenized
            segments per item (LRU). Avoids re-reading/re-tokenizing the same
            text on repeated epochs. 0 disables the cache. Ignored when
            ``tokenizer`` is None.
        exclude (Optional[Dict[str, Any]]): Row-level exclusion rules for
            Parquet sources, mapping a column name to one value or a collection
            of values. Rows matching any rule are skipped, e.g.
            ``exclude={'source': 'wmt'}`` for TinyCorpus.
        dataset_type (str): Text-cleaning recipe. ``'auto'`` (default)
            detects TinyCorpus by path name or its
            ``uid / content / lang / source`` schema and applies
            :func:`codon.data.clean_tiny_corpus` to ``content`` on read.
            Use ``'tiny_corpus'`` to force it or ``'none'`` to disable it.
        clean_kwargs (Optional[Dict[str, Any]]): Optional overrides forwarded
            to :func:`codon.data.clean_tiny_corpus` (``unescape``,
            ``detokenize``, ``dash_scope``) when cleaning is active.
    """

    def __init__(
        self,
        root: str,
        recursive: bool = False,
        encoding: str = 'utf-8',
        return_path: bool = False,
        tokenizer: Optional[PackedTokenizer] = None,
        seq_len: Optional[int] = None,
        drop_last: bool = True,
        segment: bool = True,
        shuffle: bool = False,
        seed: Optional[int] = None,
        cache_size: int = 4,
        lazy_mode: bool = True,          # new parameter
        token_cache_bytes: int = 64 * 1024 * 1024,
        exclude: Optional[Dict[str, Any]] = None,
        dataset_type: str = 'auto',
        clean_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.root = os.path.abspath(root)
        self.recursive = recursive
        self.encoding = encoding
        self.return_path = return_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.drop_last = drop_last
        self.segment = bool(segment)
        self.shuffle = shuffle
        self.seed = seed
        self.cache_size = cache_size
        self.lazy_mode = lazy_mode
        self.token_cache_bytes = max(0, int(token_cache_bytes))
        self.exclude = normalize_exclude(exclude)
        requested_dataset_type = normalize_dataset_type(dataset_type)
        self.clean_kwargs = normalize_clean_kwargs(clean_kwargs)
        self._token_cache: 'OrderedDict[int, tuple]' = OrderedDict()
        self._token_cache_used = 0

        if tokenizer is not None and seq_len is None and self.segment:
            raise ValueError(
                "seq_len must be provided when tokenizer is given and segment=True.")

        # Determine mode: Parquet or TXT
        self.is_parquet = False
        self.parquet_path = None
        self.parquet_paths: List[str] = []
        self.total_rows = 0
        self.row_group_offsets = []
        self.parquet_file = None
        self._parquet_files: List[pq.ParquetFile] = []
        self._rg_shard: List[int] = []
        self._rg_local: List[int] = []
        self._rg_kept: Optional[List[np.ndarray]] = None
        self.row_group_cache = {}
        self.cache_order = []
        if hasattr(self, '_token_cache'):
            self._token_cache.clear()
            self._token_cache_used = 0

        self.files = []          # list of file paths (or dummy for parquet)
        self.data = None         # preloaded data when lazy_mode=False

        if os.path.isfile(self.root) and self.root.lower().endswith('.parquet'):
            self.is_parquet = True
            self.parquet_paths = [self.root]
            self._init_parquet()
            if not self.lazy_mode:
                self._preload_parquet()
        else:
            if not os.path.isdir(self.root):
                raise NotADirectoryError(f"'{self.root}' is not a directory or a .parquet file.")
            shards = sorted(
                entry.path for entry in os.scandir(self.root)
                if entry.is_file() and entry.name.lower().endswith('.parquet')
            )
            has_txt = self._has_txt_files()
            # Preserve the historical priority: a directory with .txt files is
            # always read as a text directory, even if it also has parquet files.
            if has_txt:
                self._scan_txt_files()
                if not self.lazy_mode:
                    self._preload_txt_files()
            elif shards:
                self.is_parquet = True
                self.parquet_paths = shards
                self._init_parquet()
                if not self.lazy_mode:
                    self._preload_parquet()
            else:
                self._scan_txt_files()
                if not self.lazy_mode:
                    self._preload_txt_files()
        if self.exclude and not self.is_parquet:
            raise ValueError(
                "exclude is only supported for Parquet data; "
                f"got a text directory: {self.root}"
            )
        fields = None
        if self.is_parquet and self._parquet_files:
            fields = self._parquet_files[0].schema_arrow.names
        self.dataset_type = resolve_dataset_type(
            requested_dataset_type, self.root, fields)

    # ---------- initialization helpers ----------

    def _has_txt_files(self) -> bool:
        """Return True if root contains any .txt file under the scan scope."""
        if self.recursive:
            for _, _, filenames in os.walk(self.root):
                if any(name.lower().endswith('.txt') for name in filenames):
                    return True
            return False
        return any(
            entry.is_file() and entry.name.lower().endswith('.txt')
            for entry in os.scandir(self.root)
        )

    def _init_parquet(self) -> None:
        """Open Parquet shards, read metadata, build row_group_offsets."""
        self._parquet_files = []
        self._rg_shard = []
        self._rg_local = []
        self._rg_kept = [] if self.exclude else None
        offsets = [0]
        for shard_idx, path in enumerate(self.parquet_paths):
            parquet_file = pq.ParquetFile(path)
            self._parquet_files.append(parquet_file)
            if self.exclude:
                validate_exclude_fields(parquet_file.schema.names, self.exclude)
            for rg_idx in range(parquet_file.num_row_groups):
                rg_rows = parquet_file.metadata.row_group(rg_idx).num_rows
                if rg_rows <= 0:
                    continue
                self._rg_shard.append(shard_idx)
                self._rg_local.append(rg_idx)
                if self.exclude:
                    table = parquet_file.read_row_group(
                        rg_idx, columns=list(self.exclude))
                    kept = parquet_keep_indices(table, self.exclude)
                    self._rg_kept.append(kept)
                    offsets.append(offsets[-1] + len(kept))
                else:
                    offsets.append(offsets[-1] + rg_rows)
        self.total_rows = offsets[-1]
        self.row_group_offsets = offsets[:-1]
        self.parquet_file = self._parquet_files[0] if self._parquet_files else None
        self.parquet_path = (
            self.parquet_paths[0] if len(self.parquet_paths) == 1 else None
        )
        # Parquet paths are synthesised as "parquet_row_<idx>"; no per-row list.
        self.files = []
        self.row_group_cache = {}
        self.cache_order = []

    def _scan_txt_files(self) -> None:
        """Collect .txt files from root directory."""
        if self.recursive:
            for dirpath, _, filenames in os.walk(self.root):
                for fname in filenames:
                    if fname.lower().endswith('.txt'):
                        self.files.append(os.path.join(dirpath, fname))
        else:
            for entry in os.scandir(self.root):
                if entry.is_file() and entry.name.lower().endswith('.txt'):
                    self.files.append(entry.path)
        self.files.sort()
        if self.shuffle:
            rng = random.Random(self.seed)
            rng.shuffle(self.files)

    def _preload_parquet(self) -> None:
        """Read all 'content' from Parquet into self.data with progress bar."""
        total = self.total_rows
        self.data = []
        if self.exclude:
            with tqdm(total=total, desc="Loading Parquet", unit=" rows") as pbar:
                for rg_pos, (shard_idx, local_rg) in enumerate(
                        zip(self._rg_shard, self._rg_local)):
                    col = self._parquet_files[shard_idx].read_row_group(
                        local_rg, columns=['content']).column('content')
                    for local_row in self._rg_kept[rg_pos]:
                        value = col[int(local_row)].as_py()
                        self.data.append("" if value is None else value)
                    pbar.update(len(self._rg_kept[rg_pos]))
            return
        # Determine batch size for progress reporting
        batch_size = max(1000, total // 100)   # at most 100 batches
        with tqdm(total=total, desc="Loading Parquet", unit=" rows") as pbar:
            for parquet_file in self._parquet_files:
                for batch in parquet_file.iter_batches(batch_size=batch_size, columns=['content']):
                    # batch is a RecordBatch; convert 'content' column to list of strings
                    col = batch.column('content')
                    # pyarrow.array to Python list
                    texts = col.to_pylist()
                    self.data.extend(texts)
                    pbar.update(len(texts))
        # Null content cells come back as None from to_pylist(); normalise them
        # unconditionally (not only when the row count looks off).
        self.data = ["" if x is None else x for x in self.data]

    def _preload_txt_files(self) -> None:
        """Read all .txt files into self.data with progress bar."""
        self.data = []
        with tqdm(total=len(self.files), desc="Loading TXT files", unit="file") as pbar:
            for path in self.files:
                try:
                    with open(path, 'r', encoding=self.encoding) as f:
                        text = f.read()
                except Exception:
                    text = ""   # fallback to empty string
                self.data.append(text)
                pbar.update(1)

    # ---------- dataset methods ----------

    def __len__(self) -> int:
        if self.is_parquet:
            return self.total_rows
        return len(self.files)

    # Rough per-object sizes for the token cache budget (list of token ints +
    # per-segment list overhead), avoiding expensive recursive sys.getsizeof
    # walks on every insertion.
    _TOKEN_BYTES_ESTIMATE = 36
    _SEGMENT_BYTES_ESTIMATE = 120

    @classmethod
    def _segments_nbytes(cls, segments: List[List[int]]) -> int:
        # ``segment=False`` stores a flat token-id list per item.
        if segments and isinstance(segments[0], int):
            return (
                cls._SEGMENT_BYTES_ESTIMATE
                + len(segments) * cls._TOKEN_BYTES_ESTIMATE
            )
        return (
            len(segments) * cls._SEGMENT_BYTES_ESTIMATE
            + sum(len(seg) for seg in segments) * cls._TOKEN_BYTES_ESTIMATE
        )

    def _get_cached_tokens(self, idx: int):
        entry = self._token_cache.get(idx)
        if entry is None:
            return None
        self._token_cache.move_to_end(idx)
        return entry[0]

    def _put_cached_tokens(self, idx: int, segments: List[List[int]]) -> None:
        budget = self.token_cache_bytes
        size = self._segments_nbytes(segments)
        if budget <= 0 or size > budget:
            return
        old = self._token_cache.pop(idx, None)
        if old is not None:
            self._token_cache_used -= old[1]
        while self._token_cache and self._token_cache_used + size > budget:
            _, evicted = self._token_cache.popitem(last=False)
            self._token_cache_used -= evicted[1]
        self._token_cache[idx] = (segments, size)
        self._token_cache_used += size

    def _load_content(self, idx: int) -> str:
        if not self.lazy_mode:
            return self._clean_text(self.data[idx])
        if self.is_parquet:
            rg_idx = bisect.bisect_right(self.row_group_offsets, idx) - 1
            offset = idx - self.row_group_offsets[rg_idx]
            if self._rg_kept is not None:
                offset = int(self._rg_kept[rg_idx][offset])
            table = self._get_row_group_table(rg_idx)
            content = table['content'][offset].as_py()
            return self._clean_text("" if content is None else content)
        path = self.files[idx]
        try:
            with open(path, 'r', encoding=self.encoding) as f:
                return self._clean_text(f.read())
        except Exception as e:
            raise IOError(f"Failed to read '{path}': {e}")

    def _clean_text(self, text: str) -> str:
        '''Apply the selected text-cleaning recipe to one record.'''
        if self.dataset_type != 'tiny_corpus' or not text:
            return text
        return clean_tiny_corpus(text, **self.clean_kwargs)

    def __getitem__(self, idx: int) -> Union[str, List[List[int]], tuple]:
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range (0-{len(self)-1})")

        path = f"parquet_row_{idx}" if self.is_parquet else self.files[idx]

        if self.tokenizer is not None:
            cached = self._get_cached_tokens(idx)
            if cached is not None:
                content = cached
            else:
                raw = self._load_content(idx)
                token_ids = self.tokenizer.encode(raw, apply_safe_rule=False, add_special_tokens=False)
                if self.segment:
                    segments = []
                    for i in range(0, len(token_ids), self.seq_len):
                        seg = token_ids[i:i + self.seq_len]
                        if self.drop_last and len(seg) < self.seq_len:
                            continue
                        segments.append(seg)
                    content = segments
                else:
                    content = token_ids
                self._put_cached_tokens(idx, content)
        else:
            content = self._load_content(idx)

        if self.return_path:
            return path, content
        return content

    def _get_row_group_table(self, rg_idx: int):
        """Lazy cache for row groups (only used when lazy_mode=True)."""
        if self.cache_size > 0 and rg_idx in self.row_group_cache:
            # True LRU: a hit makes this row group the most recently used.
            self.cache_order.remove(rg_idx)
            self.cache_order.append(rg_idx)
            return self.row_group_cache[rg_idx]
        shard_idx = self._rg_shard[rg_idx]
        local_rg = self._rg_local[rg_idx]
        table = self._parquet_files[shard_idx].read_row_group(local_rg, columns=['content'])
        if self.cache_size > 0:
            while len(self.row_group_cache) >= self.cache_size:
                oldest = self.cache_order.pop(0)
                self.row_group_cache.pop(oldest, None)
            self.row_group_cache[rg_idx] = table
            self.cache_order.append(rg_idx)
        return table

    # ---------- stateful protocol ----------

    def state_dict(self) -> Dict[str, Any]:
        state = {
            'root': self.root,
            'recursive': self.recursive,
            'encoding': self.encoding,
            'return_path': self.return_path,
            'seq_len': self.seq_len,
            'drop_last': self.drop_last,
            'segment': self.segment,
            'shuffle': self.shuffle,
            'seed': self.seed,
            'cache_size': self.cache_size,
            'lazy_mode': self.lazy_mode,
            'is_parquet': self.is_parquet,
            'token_cache_bytes': self.token_cache_bytes,
            'exclude': (
                {field: list(values) for field, values in self.exclude.items()}
                if self.exclude else None
            ),
            'dataset_type': self.dataset_type,
            'clean_kwargs': dict(self.clean_kwargs),
        }
        if self.is_parquet:
            state['parquet_paths'] = list(self.parquet_paths)
            if self.parquet_path is not None:
                state['parquet_path'] = self.parquet_path
            state['total_rows'] = self.total_rows
        else:
            state['files'] = self.files
        # We do NOT save preloaded data (too large)
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        # Restore parameters
        self.encoding = state.get('encoding', self.encoding)
        self.return_path = state.get('return_path', self.return_path)
        self.seq_len = state.get('seq_len', self.seq_len)
        self.drop_last = state.get('drop_last', self.drop_last)
        self.segment = bool(state.get('segment', True))
        self.shuffle = state.get('shuffle', self.shuffle)
        self.seed = state.get('seed', self.seed)
        self.cache_size = state.get('cache_size', self.cache_size)
        self.lazy_mode = state.get('lazy_mode', self.lazy_mode)
        if 'exclude' in state:
            self.exclude = normalize_exclude(state.get('exclude'))
        if 'clean_kwargs' in state:
            self.clean_kwargs = normalize_clean_kwargs(state.get('clean_kwargs'))
        requested_dataset_type = self.dataset_type
        if 'dataset_type' in state:
            try:
                requested_dataset_type = normalize_dataset_type(
                    state.get('dataset_type'))
            except ValueError as exc:
                raise ValueError(f'Invalid dataset_type in state: {exc}') from exc
        token_cache_bytes = state.get('token_cache_bytes', self.token_cache_bytes)
        if token_cache_bytes != self.token_cache_bytes:
            self.token_cache_bytes = max(0, int(token_cache_bytes))
            self._token_cache.clear()
            self._token_cache_used = 0

        is_parquet = state.get('is_parquet', False)
        if is_parquet:
            self.is_parquet = True
            paths = state.get('parquet_paths')
            if not paths:
                single = state.get('parquet_path')
                paths = [single] if single else []
            self.parquet_paths = list(paths)
            self.total_rows = state.get('total_rows', 0)
            # Re-open shard(s) and rebuild metadata
            self._init_parquet()   # resets row_group_offsets, files
            if not self.lazy_mode:
                self._preload_parquet()
        else:
            self.is_parquet = False
            stored_files = state.get('files')
            if stored_files is not None:
                self.files = list(stored_files)
            if not self.lazy_mode:
                self._preload_txt_files()
        fields = None
        if self.is_parquet and self._parquet_files:
            fields = self._parquet_files[0].schema_arrow.names
        self.dataset_type = resolve_dataset_type(
            requested_dataset_type, self.root, fields)
        # root and recursive are not altered to avoid changing scan scope
