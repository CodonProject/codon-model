"""Row-level exclusion helpers for structured datasets.

An exclusion spec maps a field name to one value or a collection of values.
A row is excluded when any specified field equals one of its excluded values.
For example ``{'source': 'wmt'}`` drops every row whose ``source`` column is
``wmt``.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


def normalize_exclude(
    exclude: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, List[Any]]]:
    """Validate ``exclude`` and return a plain ``{field: [values...]}`` dict.

    ``str`` / ``bytes`` are treated as scalar values, not as sequences of
    characters.  ``None`` and an empty mapping both mean "no exclusions".
    """
    if exclude is None:
        return None
    if not isinstance(exclude, Mapping):
        raise TypeError(
            "exclude must be a mapping of field name to excluded value(s), "
            f"got {type(exclude).__name__}"
        )
    if not exclude:
        return None
    normalized: Dict[str, List[Any]] = {}
    for field, spec in exclude.items():
        if not isinstance(field, str) or not field:
            raise TypeError(f"exclude field names must be non-empty strings, got {field!r}")
        if isinstance(spec, (list, tuple, set, frozenset)):
            values = list(spec)
            if not values:
                raise ValueError(f"exclude[{field!r}] must not be an empty collection")
        else:
            values = [spec]
        normalized[field] = values
    return normalized


def validate_exclude_fields(fields: Iterable[str], exclude: Optional[Dict[str, List[Any]]]) -> None:
    """Raise a clear ``ValueError`` when an excluded field is missing."""
    if not exclude:
        return
    available = list(fields)
    missing = [field for field in exclude if field not in available]
    if missing:
        raise ValueError(
            f"exclude field(s) {missing} not found; available fields: {available}"
        )


def row_is_excluded(row: Mapping[str, Any], exclude: Dict[str, List[Any]]) -> bool:
    """Return True when a Python row dict matches any exclusion rule."""
    for field, values in exclude.items():
        if row[field] in values:
            return True
    return False


def _column_match(column, values: List[Any], field: str):
    """Build a boolean (nullable-free) match mask for one column."""
    non_null = [value for value in values if value is not None]
    match = None
    if non_null:
        try:
            value_set = pa.array(non_null, type=column.type)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
            raise ValueError(
                f"exclude values for field {field!r} are incompatible with "
                f"column type {column.type}: {values!r}"
            ) from exc
        m = pc.is_in(column, value_set=value_set)
        match = pc.fill_null(m, False)
    if len(non_null) != len(values):
        null_match = pc.fill_null(pc.is_null(column), False)
        match = null_match if match is None else pc.or_(match, null_match)
    if match is not None:
        match = pc.fill_null(match, False)
    return match


def parquet_keep_indices(table: pa.Table, exclude: Dict[str, List[Any]]) -> np.ndarray:
    """Return the row indices of ``table`` that survive ``exclude``.

    Only the columns named in ``exclude`` are touched, so this works on a
    table (or row group projection) that omits the text column.
    """
    if not exclude:
        return np.arange(table.num_rows, dtype=np.int64)
    keep = None
    for field, values in exclude.items():
        match = _column_match(table[field], values, field)
        if match is None:
            continue
        mask = pc.invert(match)
        keep = mask if keep is None else pc.and_(keep, mask)
    if keep is None:
        return np.arange(table.num_rows, dtype=np.int64)
    return np.flatnonzero(keep.to_numpy(zero_copy_only=False)).astype(np.int64)
