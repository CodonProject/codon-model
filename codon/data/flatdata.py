import csv
import bisect
import json
import random
from collections import OrderedDict
import pandas as pd
import pyarrow.parquet as pq

from typing import Any, Dict, Optional, Union, Callable

from .base import CodonDataset
from .rowfilter import (
    normalize_exclude, parquet_keep_indices,
    row_is_excluded, validate_exclude_fields,
)
from .tinycorpus import (
    TEXT_COLUMNS, clean_tiny_corpus, normalize_clean_kwargs,
    normalize_dataset_type, resolve_dataset_type,
)


class FlatColumnDataset(CodonDataset):
    '''
    A dataset wrapper that provides access to a specific column of a FlatDataset.

    This class allows treating a single column of a structured dataset (like CSV,
    JSONL, or Parquet) as a standalone dataset.

    Attributes:
        dataset (FlatDataset): The underlying source dataset.
        column (str): The name of the column to access.
    '''

    def __init__(self, source: Union['FlatDataset', str], column: str, **kwargs):
        '''
        Initializes the FlatColumnDataset.

        Args:
            source (Union[FlatDataset, str]): The source dataset instance or a
                file path to create a new FlatDataset.
            column (str): The name of the column to retrieve.
            **kwargs: Additional arguments passed to FlatDataset constructor if
                source is a path.

        Raises:
            TypeError: If source is not a FlatDataset instance or a string.
            KeyError: If the specified column does not exist in the source dataset.
        '''
        if isinstance(source, str):
            self.dataset = FlatDataset(source, **kwargs)
        elif isinstance(source, FlatDataset):
            self.dataset = source
        else:
            raise TypeError("Source must be a FlatDataset instance or a file path string")
            
        self.column = column
        
        # Verify column exists
        if self.column not in self.dataset.fields:
             raise KeyError(f"Column '{self.column}' not found in dataset fields: {self.dataset.fields}")

    def __len__(self) -> int:
        '''
        Returns the length of the dataset.

        Returns:
            int: The number of rows in the dataset.
        '''
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Any:
        '''
        Retrieves the value of the specified column at the given index.

        Args:
            idx (int): The index of the row.

        Returns:
            Any: The value in the configured column at the given index.
        '''
        parent = self.dataset
        if not isinstance(idx, int):
            raise TypeError(f"Index must be int or str, got {type(idx)}")
        if idx < 0 or idx >= parent._length:
            raise IndexError("Index out of range")
        # Resolve the parent's shuffle mapping, then read only the requested
        # column (for Parquet this avoids decoding the other columns).
        real_idx = parent._indices[idx]
        return parent.get_value(real_idx, self.column)

    def to_flat_dataset(self) -> 'MappedFlatDataset':
        '''
        Converts the column data to a FlatDataset.

        This method extracts the column values and creates a new MappedFlatDataset
        that treats each dictionary value as a row. Supports chaining for nested
        dictionary structures.

        Returns:
            MappedFlatDataset: A new dataset where each row is the dictionary value
                from the specified column.

        Raises:
            TypeError: If any value in the column is not a dictionary.
        '''
        def extract_column_as_row(row: Dict[str, Any]) -> Dict[str, Any]:
            '''
            Extracts the column value from a row and validates it is a dict.

            Args:
                row (Dict[str, Any]): The source row.

            Returns:
                Dict[str, Any]: The column value (must be a dictionary).

            Raises:
                TypeError: If the column value is not a dictionary.
            '''
            col_value = row[self.column]
            if not isinstance(col_value, dict):
                raise TypeError(
                    f"Column '{self.column}' value must be a dictionary, "
                    f"got {type(col_value).__name__}"
                )
            return col_value

        return MappedFlatDataset(
            parent_dataset=self.dataset,
            map_fn=extract_column_as_row,
            in_memory=self.dataset.in_memory
        )


class FlatDataset(CodonDataset):
    '''
    A dataset implementation for flat file formats (JSONL, CSV, Parquet).

    This class supports both in-memory loading (for smaller datasets) and
    lazy loading (for larger datasets) to efficiently handle data access.

    Attributes:
        path (str): The file path to the dataset.
        in_memory (bool): Whether to load the entire dataset into memory.
        shuffle (bool): Whether to shuffle the data indices.
    '''

    def __init__(
        self,
        path: str,
        in_memory: bool = False,
        shuffle: bool = False,
        exclude: Optional[Dict[str, Any]] = None,
        dataset_type: str = 'auto',
        clean_kwargs: Optional[Dict[str, Any]] = None,
    ):
        '''
        Initializes the FlatDataset.

        Args:
            path (str): The file path to the dataset (supports .jsonl, .csv, .parquet).
            in_memory (bool): If True, loads all data into memory. If False,
                uses lazy loading (offsets for text files, row groups for Parquet).
                Defaults to False.
            shuffle (bool): If True, shuffles the access indices. Defaults to False.
            exclude (Optional[Dict[str, Any]]): Row-level exclusion rules, e.g.
                ``{'source': 'wmt'}`` or ``{'source': ['wmt', 'zh2en']}``.
                Rows matching any rule are hidden from the dataset view.
            dataset_type (str): Text-cleaning recipe. ``'auto'`` (default)
                detects TinyCorpus by path name or its
                ``uid / content / lang / source`` schema and cleans the
                ``content`` column on read. ``'tiny_corpus'`` forces cleaning;
                ``'none'`` disables it.
            clean_kwargs (Optional[Dict[str, Any]]): Overrides forwarded to
                :func:`codon.data.clean_tiny_corpus`.
        '''
        self.path = path
        self.in_memory = in_memory
        self.shuffle = shuffle
        self.exclude = normalize_exclude(exclude)
        requested_dataset_type = normalize_dataset_type(dataset_type)
        self.clean_kwargs = normalize_clean_kwargs(clean_kwargs)
        self.dataset_type = 'none'
        self._data = []
        self._offsets = []
        self._indices = []
        self._file_type = self._detect_file_type(path)
        self._length = 0
        self._columns = []
        
        # Parquet specific
        self._pq_file = None
        self._pq_meta = None
        self._rg_offsets = []
        self._rg_cache = OrderedDict()
        self._rg_cache_size = 4
        # Parquet row exclusion: per-row-group kept physical row indices and
        # their cumulative offsets over the filtered view.
        self._filter_kept = None
        self._filter_offsets = None
        # Reused file handle for lazy JSONL / CSV reads

        if self.in_memory:
            self._load_all()
            if self.exclude:
                validate_exclude_fields(self._columns, self.exclude)
                self._data = [
                    row for row in self._data
                    if not row_is_excluded(row, self.exclude)
                ]
                self._length = len(self._data)
        else:
            self._setup_lazy_loading()
        
        if self.shuffle:
            self._indices = list(range(self._length))
            random.shuffle(self._indices)
        else:
            self._indices = range(self._length)
        self.dataset_type = resolve_dataset_type(
            requested_dataset_type, self.path, self._columns or None)

    def _detect_file_type(self, path: str) -> str:
        '''
        Detects the file type based on the file extension.

        Args:
            path (str): The file path.

        Returns:
            str: The detected file type ('jsonl', 'csv', or 'parquet').

        Raises:
            ValueError: If the file extension is not supported.
        '''
        if path.endswith('.jsonl'):
            return 'jsonl'
        elif path.endswith('.csv'):
            return 'csv'
        elif path.endswith('.parquet'):
            return 'parquet'
        else:
            raise ValueError(f"Unsupported file type: {path}")

    def _load_all(self):
        '''
        Loads the entire dataset into memory.
        '''
        if self._file_type == 'jsonl':
            with open(self.path, 'r', encoding='utf-8') as f:
                self._data = [json.loads(line) for line in f]
            if self._data:
                self._columns = list(self._data[0].keys())
        elif self._file_type == 'csv':
            df = pd.read_csv(self.path)
            self._data = df.to_dict('records')
            self._columns = df.columns.tolist()
        elif self._file_type == 'parquet':
            df = pd.read_parquet(self.path)
            self._data = df.to_dict('records')
            self._columns = df.columns.tolist()
        
        self._length = len(self._data)

    def _setup_lazy_loading(self):
        '''
        Sets up lazy loading by calculating file offsets or metadata.
        '''
        if self._file_type == 'csv' and self.exclude:
            raise ValueError(
                "Row exclusion for lazy CSV is not supported; pass "
                "in_memory=True or convert the file to Parquet/JSONL"
            )
        if self._file_type == 'jsonl':
            with open(self.path, 'rb') as f:
                offset = 0
                for line in f:
                    self._offsets.append(offset)
                    offset += len(line)
            self._length = len(self._offsets)
            # Peek first line for columns
            if self._length > 0:
                with open(self.path, 'r', encoding='utf-8') as f:
                    self._columns = list(json.loads(f.readline()).keys())
            if self.exclude:
                validate_exclude_fields(self._columns, self.exclude)
                kept_offsets = []
                with open(self.path, 'rb') as f:
                    for line_offset in self._offsets:
                        f.seek(line_offset)
                        row = json.loads(f.readline())
                        if not row_is_excluded(row, self.exclude):
                            kept_offsets.append(line_offset)
                self._offsets = kept_offsets
                self._length = len(kept_offsets)
                    
        elif self._file_type == 'csv':
            with open(self.path, 'rb') as f:
                # Read header
                header_line = f.readline()
                self._columns = header_line.decode('utf-8').strip().split(',')
                offset = len(header_line)
                while True:
                    current_offset = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    self._offsets.append(current_offset)
            self._length = len(self._offsets)
            
        elif self._file_type == 'parquet':
            self._pq_file = pq.ParquetFile(self.path)
            self._pq_meta = self._pq_file.metadata
            self._length = self._pq_meta.num_rows
            self._columns = self._pq_file.schema.names
            offsets = []
            acc = 0
            for i in range(self._pq_file.num_row_groups):
                offsets.append(acc)
                acc += self._pq_meta.row_group(i).num_rows
            self._rg_offsets = offsets
            if self.exclude:
                validate_exclude_fields(self._columns, self.exclude)
                kept_per_group = []
                filtered_offsets = [0]
                for rg_idx in range(self._pq_file.num_row_groups):
                    table = self._pq_file.read_row_group(
                        rg_idx, columns=list(self.exclude))
                    keep = parquet_keep_indices(table, self.exclude)
                    kept_per_group.append(keep)
                    filtered_offsets.append(filtered_offsets[-1] + len(keep))
                self._filter_kept = kept_per_group
                self._filter_offsets = filtered_offsets
                self._length = filtered_offsets[-1]

    def _read_row_group(self, rg_idx: int, columns):
        '''Small LRU cache over row-group tables for lazy Parquet access.'''
        key = (rg_idx, tuple(columns))
        cache = self._rg_cache
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        table = self._pq_file.read_row_group(rg_idx, columns=list(columns))
        cache[key] = table
        while len(cache) > self._rg_cache_size:
            cache.popitem(last=False)
        return table

    @property
    def fields(self) -> list[str]:
        '''
        Returns the list of column names in the dataset.

        Returns:
            list[str]: A list of column names.
        '''
        return self._columns

    def __len__(self) -> int:
        '''
        Returns the number of rows in the dataset.

        Returns:
            int: The total number of rows.
        '''
        return self._length

    def __getitem__(self, idx: Union[int, str]) -> Union[Dict[str, Any], 'FlatColumnDataset']:
        '''
        Retrieves a row by index or a column wrapper by name.

        Args:
            idx (Union[int, str]): The row index (int) or column name (str).

        Returns:
            Union[Dict[str, Any], FlatColumnDataset]: If idx is an int, returns
            the row data as a dictionary. If idx is a str, returns a
            FlatColumnDataset wrapper for that column.

        Raises:
            TypeError: If idx is not an int or str.
            IndexError: If the numeric index is out of range.
        '''
        if isinstance(idx, str):
            return FlatColumnDataset(self, idx)
        
        if not isinstance(idx, int):
            raise TypeError(f"Index must be int or str, got {type(idx)}")

        if idx < 0 or idx >= self._length:
            raise IndexError("Index out of range")
        
        real_idx = self._indices[idx]
        return self.get_value(real_idx)

    def get_value(self, idx: int, column: Optional[str] = None) -> Any:
        '''
        Retrieves the value at the specified index, optionally for a specific column.

        Args:
            idx (int): The real index of the row (after shuffling logic).
            column (Optional[str]): The specific column name to retrieve.
                If None, returns the entire row.

        Returns:
            Any: The value of the column or the full row dictionary.

        Raises:
            RuntimeError: If an unexpected file type handling path is reached.
        '''
        # Handle in-memory access
        if self.in_memory:
            row = self._data[idx]
            if column:
                return self._clean_value(row[column], column)
            return self._clean_row(row)

        # Handle lazy loading
        if self._file_type == 'jsonl':
            # Read with a scoped handle: persistent handles would keep the file
            # locked on Windows and break temp-dir cleanup.
            with open(self.path, 'r', encoding='utf-8', newline='') as f:
                f.seek(self._offsets[idx])
                row = json.loads(f.readline())
            if column:
                return self._clean_value(row[column], column)
            return self._clean_row(row)
                
        elif self._file_type == 'csv':
            with open(self.path, 'r', encoding='utf-8', newline='') as f:
                f.seek(self._offsets[idx])
                reader = csv.reader(f)
                values = next(reader)
            row = dict(zip(self._columns, values))
            if column:
                return self._clean_value(row[column], column)
            return self._clean_row(row)
                
        elif self._file_type == 'parquet':
            if self.exclude:
                rg_idx = bisect.bisect_right(self._filter_offsets, idx) - 1
                local_kept = idx - self._filter_offsets[rg_idx]
                idx = self._rg_offsets[rg_idx] + int(
                    self._filter_kept[rg_idx][local_kept])
            # Map idx to row group via precomputed offsets (O(log G))
            row_group_index = bisect.bisect_right(self._rg_offsets, idx) - 1
            row_in_group = idx - self._rg_offsets[row_group_index]
            
            # Optimization: Read specific column only if requested
            cols_to_read = [column] if column else self._columns
            
            # Read just the necessary columns from that row group (cached)
            table = self._read_row_group(row_group_index, cols_to_read)
            
            if column:
                # If single column requested, return the value directly
                value = table.column(column)[row_in_group].as_py()
                return self._clean_value(value, column)
            else:
                # Return full row dict
                row_data = {}
                for col_name in self._columns:
                    val = table.column(col_name)[row_in_group].as_py()
                    row_data[col_name] = val
                return self._clean_row(row_data)
        
        raise RuntimeError("Should not reach here")

    def _clean_value(self, value: Any, column: str) -> Any:
        '''Clean a text value when TinyCorpus cleaning is active.'''
        if (self.dataset_type == 'tiny_corpus' and column in TEXT_COLUMNS
                and isinstance(value, str)):
            return clean_tiny_corpus(value, **self.clean_kwargs)
        return value

    def _clean_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        '''Return a row with active text-cleaning recipes applied to content.'''
        if self.dataset_type != 'tiny_corpus':
            return row
        cleaned = dict(row)
        for column in TEXT_COLUMNS:
            value = cleaned.get(column)
            if isinstance(value, str):
                cleaned[column] = clean_tiny_corpus(
                    value, **self.clean_kwargs)
        return cleaned


class MappedFlatDataset(FlatDataset):
    '''
    A dataset that applies a mapping function to rows from a parent FlatDataset.

    This class enables lazy transformation of data without materializing all rows
    into memory. It supports chaining transformations for nested data structures.

    Attributes:
        parent_dataset (FlatDataset): The source dataset to read from.
        map_fn (Callable): Function that transforms each row.
        in_memory (bool): Whether to cache mapped data in memory.
    '''

    def __init__(
        self,
        parent_dataset: FlatDataset,
        map_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        in_memory: bool = False,
        shuffle: bool = False
    ):
        '''
        Initializes the MappedFlatDataset.

        Args:
            parent_dataset (FlatDataset): The source dataset to read from.
            map_fn (Callable): Function that transforms each row dictionary.
                Should accept a dict and return a dict.
            in_memory (bool): If True, caches all mapped rows in memory.
                Defaults to False.
            shuffle (bool): If True, shuffles the access indices. Defaults to False.
        '''
        self.parent_dataset = parent_dataset
        self.map_fn = map_fn
        self.in_memory = in_memory
        self.shuffle = shuffle
        self._data = []
        self._indices = []
        self._length = parent_dataset._length
        self._columns = []
        self._file_type = 'mapped'

        # Peek first row to determine columns
        if self._length > 0:
            first_row = self.map_fn(parent_dataset[0])
            self._columns = list(first_row.keys())

        if self.in_memory:
            self._load_all_mapped()

        if self.shuffle:
            self._indices = list(range(self._length))
            random.shuffle(self._indices)
        else:
            self._indices = range(self._length)

    def _load_all_mapped(self):
        '''
        Loads all mapped rows into memory.
        '''
        self._data = []
        for i in range(self._length):
            row = self.parent_dataset[i]
            mapped_row = self.map_fn(row)
            self._data.append(mapped_row)

    def get_value(self, idx: int, column: Optional[str] = None) -> Any:
        '''
        Retrieves the value at the specified index, optionally for a specific column.

        Args:
            idx (int): The real index of the row.
            column (Optional[str]): The specific column name to retrieve.
                If None, returns the entire row.

        Returns:
            Any: The value of the column or the full row dictionary.
        '''
        if self.in_memory:
            row = self._data[idx]
            if column:
                return row[column]
            return row

        # Lazy loading: fetch from parent and apply mapping
        parent_row = self.parent_dataset[idx]
        mapped_row = self.map_fn(parent_row)
        if column:
            return mapped_row[column]
        return mapped_row
