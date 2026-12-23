import os
import random
import bisect
from collections import OrderedDict
from typing import List, Optional, Dict, Any, Union

import pyarrow.parquet as pq
from tqdm import tqdm   # progress bar

from codon.data.base import CodonDataset
from codon.utils.tokens import PackedTokenizer


class TextFileDataset(CodonDataset):
    """
    Map-style dataset that loads text from either:
        - A directory of .txt files (original behavior)
        - A single .parquet file (lazy or preloaded)

    Args:
        root (str): Root directory to scan for .txt files, OR a path to a .parquet file.
        recursive (bool): If True, scan subdirectories recursively (ignored for Parquet).
        encoding (str): File encoding to use when reading .txt files (ignored for Parquet).
        return_path (bool): If True, __getitem__ returns (path, content);
            for Parquet, path is "parquet_row_<idx>".
        tokenizer (Optional[PackedTokenizer]): Tokenizer to apply to file content.
            If None, raw text is returned.
        seq_len (Optional[int]): Length of each token segment. Required if tokenizer given.
        drop_last (bool): If True, discard the last segment if length < seq_len.
        shuffle (bool): If True, shuffle the file list at initialization (ignored for Parquet).
        seed (Optional[int]): Random seed for shuffling.
        cache_size (int): Number of row groups to keep in cache (for Parquet lazy mode only).
        lazy_mode (bool): If True (default), load data on demand.
            If False, preload all data at initialization (shows progress bar).
        token_cache_bytes (int): Approximate byte budget for caching tokenized
            segments per item (LRU). Avoids re-reading/re-tokenizing the same
            text on repeated epochs. 0 disables the cache. Ignored when
            ``tokenizer`` is None.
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
        shuffle: bool = False,
        seed: Optional[int] = None,
        cache_size: int = 4,
        lazy_mode: bool = True,          # new parameter
        token_cache_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.root = os.path.abspath(root)
        self.recursive = recursive
        self.encoding = encoding
        self.return_path = return_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.seed = seed
        self.cache_size = cache_size
        self.lazy_mode = lazy_mode
        self.token_cache_bytes = max(0, int(token_cache_bytes))
        self._token_cache: 'OrderedDict[int, tuple]' = OrderedDict()
        self._token_cache_used = 0

        if tokenizer is not None and seq_len is None:
            raise ValueError("seq_len must be provided when tokenizer is given.")

        # Determine mode: Parquet or TXT
        self.is_parquet = False
        self.parquet_path = None
        self.total_rows = 0
        self.row_group_offsets = []
        self.parquet_file = None
        self.row_group_cache = {}
        self.cache_order = []
        if hasattr(self, '_token_cache'):
            self._token_cache.clear()
            self._token_cache_used = 0

        self.files = []          # list of file paths (or dummy for parquet)
        self.data = None         # preloaded data when lazy_mode=False

        if os.path.isfile(self.root) and self.root.lower().endswith('.parquet'):
            self.is_parquet = True
            self.parquet_path = self.root
            self._init_parquet()
            if not self.lazy_mode:
                self._preload_parquet()
        else:
            if not os.path.isdir(self.root):
                raise NotADirectoryError(f"'{self.root}' is not a directory or a .parquet file.")
            self._scan_txt_files()
            if not self.lazy_mode:
                self._preload_txt_files()

    # ---------- initialization helpers ----------

    def _init_parquet(self) -> None:
        """Open Parquet file, read metadata, build row_group_offsets."""
        self.parquet_file = pq.ParquetFile(self.parquet_path)
        self.total_rows = self.parquet_file.metadata.num_rows
        offsets = [0]
        for i in range(self.parquet_file.num_row_groups):
            rg = self.parquet_file.metadata.row_group(i)
            offsets.append(offsets[-1] + rg.num_rows)
        self.row_group_offsets = offsets[:-1]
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
        if self.parquet_file is None:
            self.parquet_file = pq.ParquetFile(self.parquet_path)
        total = self.total_rows
        self.data = []
        # Determine batch size for progress reporting
        batch_size = max(1000, total // 100)   # at most 100 batches
        with tqdm(total=total, desc="Loading Parquet", unit=" rows") as pbar:
            for batch in self.parquet_file.iter_batches(batch_size=batch_size, columns=['content']):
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
            return self.data[idx]
        if self.is_parquet:
            rg_idx = bisect.bisect_right(self.row_group_offsets, idx) - 1
            offset = idx - self.row_group_offsets[rg_idx]
            table = self._get_row_group_table(rg_idx)
            content = table['content'][offset].as_py()
            return "" if content is None else content
        path = self.files[idx]
        try:
            with open(path, 'r', encoding=self.encoding) as f:
                return f.read()
        except Exception as e:
            raise IOError(f"Failed to read '{path}': {e}")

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
                segments = []
                for i in range(0, len(token_ids), self.seq_len):
                    seg = token_ids[i:i + self.seq_len]
                    if self.drop_last and len(seg) < self.seq_len:
                        continue
                    segments.append(seg)
                content = segments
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
        table = self.parquet_file.read_row_group(rg_idx, columns=['content'])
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
            'shuffle': self.shuffle,
            'seed': self.seed,
            'cache_size': self.cache_size,
            'lazy_mode': self.lazy_mode,
            'is_parquet': self.is_parquet,
            'token_cache_bytes': self.token_cache_bytes,
        }
        if self.is_parquet:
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
        self.shuffle = state.get('shuffle', self.shuffle)
        self.seed = state.get('seed', self.seed)
        self.cache_size = state.get('cache_size', self.cache_size)
        self.lazy_mode = state.get('lazy_mode', self.lazy_mode)
        token_cache_bytes = state.get('token_cache_bytes', self.token_cache_bytes)
        if token_cache_bytes != self.token_cache_bytes:
            self.token_cache_bytes = max(0, int(token_cache_bytes))
            self._token_cache.clear()
            self._token_cache_used = 0

        is_parquet = state.get('is_parquet', False)
        if is_parquet:
            self.is_parquet = True
            self.parquet_path = state.get('parquet_path')
            self.total_rows = state.get('total_rows', 0)
            # Re-open file and rebuild metadata
            self.parquet_file = pq.ParquetFile(self.parquet_path)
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
        # root and recursive are not altered to avoid changing scan scope
