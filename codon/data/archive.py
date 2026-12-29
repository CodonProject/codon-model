"""Shared TAR archive helpers for the data package.

The module provides path discovery, safe member-name handling, cached
extraction for compressed archives, direct random access to uncompressed
``.tar`` archives and small manifest readers used by the TAR datasets.

Compressed archives (``.tar.gz`` / ``.tgz``) are not seekable: locating an
arbitrary member requires decompressing from the start.  Random-access
datasets therefore materialise the archive once into a cache directory
(``mode='extract'``); streaming iterable datasets read compressed archives in
a single sequential pass instead.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import random
import re
import shutil
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

ARCHIVE_SUFFIXES: Tuple[str, ...] = (
    '.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar.xz', '.txz',
)

_MANIFEST_SUFFIXES = ('.csv', '.tsv', '.jsonl', '.json', '.lst', '.list', '.txt')
_MEDIA_SUFFIXES = (
    '.wav', '.flac', '.ogg', '.mp3', '.m4a', '.aac', '.opus',
    '.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif', '.tif', '.tiff',
    '.ppm', '.pgm',
)

_tar_local = threading.local()


def is_archive_name(name: Any) -> bool:
    """Return True when ``name`` ends with a supported archive suffix."""
    lowered = str(name).lower()
    return any(lowered.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


def is_archive_path(path: Any) -> bool:
    """Return True when ``path`` is an existing archive file."""
    candidate = Path(path)
    return candidate.is_file() and is_archive_name(candidate.name)


def is_compressed_archive(path: Any) -> bool:
    lowered = str(path).lower()
    return lowered.endswith(('.gz', '.tgz', '.bz2', '.tbz2', '.xz', '.txz'))


def _open_mode(archive: Path) -> str:
    lowered = archive.name.lower()
    if lowered.endswith(('.tar.gz', '.tgz')):
        return 'r:gz'
    if lowered.endswith(('.tar.bz2', '.tbz2')):
        return 'r:bz2'
    if lowered.endswith(('.tar.xz', '.txz')):
        return 'r:xz'
    return 'r:'


def _stream_mode(archive: Path) -> str:
    lowered = archive.name.lower()
    if lowered.endswith(('.tar.gz', '.tgz')):
        return 'r|gz'
    if lowered.endswith(('.tar.bz2', '.tbz2')):
        return 'r|bz2'
    if lowered.endswith(('.tar.xz', '.txz')):
        return 'r|xz'
    return 'r|'


def _directory_is_archive_root(directory: Path) -> bool:
    """Heuristic: directory holds archives (and manifests), not media trees."""
    try:
        entries = list(directory.iterdir())
    except OSError:
        return False
    for entry in entries:
        if entry.name == '.codon_cache':
            continue
        if entry.is_dir():
            return False
        lowered = entry.name.lower()
        if is_archive_name(lowered):
            continue
        if any(lowered.endswith(suffix) for suffix in _MANIFEST_SUFFIXES):
            continue
        return False
    return True


def resolve_archive_paths(path: Any) -> Optional[List[Path]]:
    """Resolve an archive-style input into existing archive paths.

    ``path`` may be an archive file, a directory containing archives,
    a glob pattern, or a sequence of any of those.  ``None`` is returned when
    the input does not look like an archive source (for example a directory of
    plain image/audio files), so callers can fall back to their normal layout.
    """
    if isinstance(path, (str, os.PathLike)):
        tokens: List[Any] = [path]
    elif isinstance(path, Sequence) and not isinstance(path, (bytes, bytearray)):
        tokens = list(path)
    else:
        return None

    resolved: List[Path] = []
    for token in tokens:
        text = os.fspath(token)
        if glob.has_magic(text):
            for match in glob.glob(text, recursive=True):
                candidate = Path(match)
                if is_archive_path(candidate):
                    resolved.append(candidate.resolve())
            continue
        candidate = Path(text)
        if candidate.is_file():
            if is_archive_name(candidate.name):
                resolved.append(candidate.resolve())
            continue
        if candidate.is_dir():
            archives = sorted(
                child.resolve()
                for child in candidate.iterdir()
                if child.is_file() and is_archive_name(child.name)
            )
            if archives and _directory_is_archive_root(candidate):
                resolved.extend(archives)
            continue
        if is_archive_name(candidate.name):
            raise FileNotFoundError(f'Archive path does not exist: {candidate}')
    if not resolved:
        return None
    unique: List[Path] = []
    seen = set()
    for archive in resolved:
        key = str(archive)
        if key in seen:
            continue
        seen.add(key)
        unique.append(archive)
    return unique


def normalize_member_name(name: str) -> str:
    """Normalize a TAR member name to a safe POSIX relative path."""
    text = str(name).replace('\\', '/')
    while text.startswith('./'):
        text = text[2:]
    if not text or text.startswith('/') or re.match(r'^[A-Za-z]:', text):
        raise ValueError(f'unsafe archive member name: {name!r}')
    parts = [part for part in text.split('/') if part not in ('', '.')]
    if not parts or any(part == '..' for part in parts):
        raise ValueError(f'unsafe archive member name: {name!r}')
    return '/'.join(parts)


def normalize_manifest_spec(spec: Any) -> str:
    """Normalize a manifest path (dropping leading ``..``/drive components)."""
    text = str(spec).replace('\\', '/')
    parts = [part for part in text.split('/') if part not in ('', '.', '..')]
    if parts and re.match(r'^[A-Za-z]:$', parts[0]):
        parts = parts[1:]
    return '/'.join(parts)


def _normalize_extensions(extensions: Optional[Sequence[str]]) -> Optional[Tuple[str, ...]]:
    if extensions is None:
        return None
    normalized = tuple(str(ext).lower() if str(ext).startswith('.') else '.' + str(ext).lower()
                       for ext in extensions)
    return normalized or None


def member_matches_extensions(name: str, extensions: Optional[Sequence[str]]) -> bool:
    normalized = _normalize_extensions(extensions)
    if normalized is None:
        return True
    return name.lower().endswith(normalized)


def list_tar_members(
    archive: Path,
    extensions: Optional[Sequence[str]] = None,
) -> List[Tuple[str, int]]:
    """List file members of a seekable (uncompressed) TAR archive."""
    result: List[Tuple[str, int]] = []
    normalized = _normalize_extensions(extensions)
    with tarfile.open(Path(archive), _open_mode(Path(archive))) as handle:
        for member in handle:
            if not member.isfile():
                continue
            try:
                name = normalize_member_name(member.name)
            except ValueError:
                continue
            if normalized is None or name.lower().endswith(normalized):
                result.append((name, int(member.size)))
    return result


class _FileLock:
    """Small portable lock-file context manager (best effort, stale-aware)."""

    def __init__(self, path: Path, timeout: float = 6 * 3600.0, poll: float = 0.05) -> None:
        self.path = Path(path)
        self.timeout = float(timeout)
        self.poll = float(poll)
        self._fd: Optional[int] = None

    def __enter__(self) -> '_FileLock':
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                try:
                    os.write(fd, f'{os.getpid()}\n'.encode('ascii'))
                finally:
                    os.close(fd)
                self._fd = fd
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                    if age > 6 * 3600.0:
                        self.path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'timed out waiting for archive cache lock: {self.path}')
                time.sleep(self.poll)

    def __exit__(self, exc_type, exc, tb) -> None:
        self._fd = None
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def _cache_key(archive: Path, extensions: Optional[Sequence[str]]) -> str:
    stat = archive.stat()
    normalized_ext = _normalize_extensions(extensions)
    payload = '|'.join([
        str(archive.resolve()),
        str(stat.st_size),
        str(stat.st_mtime_ns),
        ','.join(normalized_ext) if normalized_ext is not None else '*',
    ])
    digest = hashlib.sha1(payload.encode('utf-8')).hexdigest()[:16]
    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', archive.name)
    return f'{safe_name}-{digest}'


def default_archive_cache_dir(archive: Path) -> Path:
    return Path(archive).resolve().parent / '.codon_cache' / 'archives'


def extract_archive(
    archive: Path,
    cache_dir: Optional[Union[str, Path]] = None,
    extensions: Optional[Sequence[str]] = None,
) -> Path:
    """Materialise a TAR archive into a shared cache and return its root.

    The cache directory is keyed by archive path, size, mtime and extension
    filter.  Extraction is atomic (temporary directory + rename), guarded by a
    lock file and reused by all workers/ranks.
    """
    archive = Path(archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f'Archive path does not exist: {archive}')
    cache_root = Path(cache_dir) if cache_dir is not None else default_archive_cache_dir(archive)
    cache_root = cache_root.resolve()
    key = _cache_key(archive, extensions)
    destination = cache_root / key
    marker = destination / '.complete'
    if marker.is_file():
        return destination
    cache_root.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / f'.{key}.lock'
    with _FileLock(lock_path):
        if marker.is_file():
            return destination
        if destination.exists():
            shutil.rmtree(destination, ignore_errors=True)
        temp_dir = cache_root / f'.{key}.tmp-{os.getpid()}-{threading.get_ident()}'
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        temp_dir.mkdir(parents=True)
        extracted = 0
        skipped = 0
        normalized = _normalize_extensions(extensions)
        try:
            with tarfile.open(archive, _stream_mode(archive)) as handle:
                for member in handle:
                    if not member.isfile():
                        continue
                    try:
                        name = normalize_member_name(member.name)
                    except ValueError:
                        skipped += 1
                        continue
                    if normalized is not None and not name.lower().endswith(normalized):
                        continue
                    target = temp_dir.joinpath(*name.split('/'))
                    # Guard against accidental escapes through odd names.
                    try:
                        target.resolve().relative_to(temp_dir.resolve())
                    except ValueError:
                        skipped += 1
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = handle.extractfile(member)
                    if source is None:
                        continue
                    with source, open(target, 'wb') as sink:
                        shutil.copyfileobj(source, sink, length=1024 * 1024)
                    try:
                        os.utime(target, (member.mtime, member.mtime))
                    except OSError:
                        pass
                    extracted += 1
            marker_payload = {
                'archive': str(archive),
                'members': extracted,
                'skipped': skipped,
                'extensions': list(_normalize_extensions(extensions) or ()),
            }
            (temp_dir / '.complete').write_text(
                json.dumps(marker_payload), encoding='utf-8'
            )
            if destination.exists():
                shutil.rmtree(destination, ignore_errors=True)
            os.replace(temp_dir, destination)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
    return destination


def _get_tar_entry(archive: Path) -> Tuple[tarfile.TarFile, Dict[str, tarfile.TarInfo]]:
    handles = getattr(_tar_local, 'handles', None)
    if handles is None:
        handles = {}
        _tar_local.handles = handles
    key = str(Path(archive).resolve())
    entry = handles.get(key)
    if entry is None:
        handle = tarfile.open(key, _open_mode(Path(archive)))
        members = {
            member.name: member
            for member in handle.getmembers()
            if member.isfile()
        }
        entry = (handle, members)
        handles[key] = entry
    return entry


def read_tar_member(archive: Path, member_name: str) -> bytes:
    """Read one file member from an uncompressed TAR archive (thread local)."""
    handle, members = _get_tar_entry(Path(archive))
    info = members.get(member_name)
    if info is None:
        try:
            normalized = normalize_member_name(member_name)
        except ValueError:
            normalized = member_name
        info = members.get(normalized)
    if info is None:
        raise KeyError(f'Archive member not found: {member_name!r} in {archive}')
    stream = handle.extractfile(info)
    if stream is None:
        raise IOError(f'Cannot read archive member: {member_name!r} in {archive}')
    with stream:
        return stream.read()


def iter_tar_members(
    archive: Path,
    extensions: Optional[Sequence[str]] = None,
) -> Iterator[Tuple[str, bytes]]:
    """Yield ``(member_name, payload)`` sequentially from a TAR archive.

    Works for both compressed and uncompressed archives using a streaming
    ``tarfile`` read mode, so a compressed archive is decompressed exactly
    once and never materialised on disk.
    """
    archive = Path(archive)
    normalized = _normalize_extensions(extensions)
    with tarfile.open(archive, _stream_mode(archive)) as handle:
        for member in handle:
            if not member.isfile():
                continue
            try:
                name = normalize_member_name(member.name)
            except ValueError:
                continue
            if normalized is not None and not name.lower().endswith(normalized):
                continue
            stream = handle.extractfile(member)
            if stream is None:
                continue
            with stream:
                yield name, stream.read()


def close_tar_readers() -> None:
    """Close TAR handles cached in the current thread."""
    handles = getattr(_tar_local, 'handles', None)
    if not handles:
        return
    for handle, _ in handles.values():
        try:
            handle.close()
        except Exception:
            pass
    handles.clear()


class ManifestMatcher:
    """Fast manifest path -> label matcher for streaming archive readers."""

    MISSING = object()

    def __init__(self, entries: Sequence[Tuple[str, Any]]) -> None:
        self._exact: Dict[str, Any] = {}
        self._by_basename: Dict[str, List[Tuple[str, Any]]] = {}
        for spec, label in entries:
            normalized = normalize_manifest_spec(spec)
            self._exact[normalized] = label
            basename = normalized.rsplit('/', 1)[-1]
            self._by_basename.setdefault(basename, []).append((normalized, label))

    def __len__(self) -> int:
        return len(self._exact)

    def match(self, member_name: str) -> Any:
        normalized = normalize_manifest_spec(member_name)
        if normalized in self._exact:
            return self._exact[normalized]
        basename = normalized.rsplit('/', 1)[-1]
        candidates = self._by_basename.get(basename, ())
        if len(candidates) == 1:
            return candidates[0][1]
        for spec, label in candidates:
            if normalized.endswith('/' + spec) or spec.endswith('/' + normalized):
                return label
        return self.MISSING


def _looks_like_media(token: str) -> bool:
    lowered = token.lower()
    return any(lowered.endswith(suffix) for suffix in _MEDIA_SUFFIXES)


def read_manifest_entries(
    path: Union[str, Path],
    manifest_format: Optional[str] = None,
    path_keys: Sequence[str] = ('audio', 'path', 'file', 'image', 'url'),
    label_keys: Sequence[str] = ('label', 'class', 'speaker', 'target'),
) -> List[Tuple[str, Any]]:
    """Read manifest entries as ``(path_spec, label)`` without resolving paths.

    Supports CSV/TSV (dict columns), JSONL and whitespace-delimited file lists
    (``.lst``/``.list`` or ``manifest_format='filelist'``).  For file lists the
    path column is the first token that looks like a media file, falling back
    to the second token (or first) so Wenet-style ``utt_id wav_path txt_path``
    rows work; labels come from the explicit ``label/class/speaker/target``
    column when present.
    """
    manifest = Path(path)
    if not manifest.is_file():
        raise FileNotFoundError(f'Manifest not found: {manifest}')
    suffix = manifest.suffix.lower()
    fmt = (manifest_format or '').lower()
    entries: List[Tuple[str, Any]] = []
    if fmt in ('filelist', 'list', 'lst') or (not fmt and suffix in ('.lst', '.list', '.txt')):
        with manifest.open('r', encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                tokens = line.split()
                media_tokens = [token for token in tokens if _looks_like_media(token)]
                if media_tokens:
                    spec = media_tokens[0]
                elif len(tokens) > 1:
                    spec = tokens[1]
                else:
                    spec = tokens[0]
                entries.append((spec, None))
        return entries
    if fmt == 'jsonl' or (not fmt and suffix == '.jsonl'):
        with manifest.open('r', encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                item = json.loads(line)
                spec = None
                for key in path_keys:
                    if item.get(key) is not None:
                        spec = item[key]
                        break
                if spec is None:
                    raise ValueError(f'Manifest line missing path field: {line!r}')
                label = None
                for key in label_keys:
                    if item.get(key) is not None:
                        label = item[key]
                        break
                entries.append((str(spec), label))
        return entries
    if fmt in ('csv', 'tsv') or (not fmt and suffix in ('.csv', '.tsv')):
        delimiter = ',' if (fmt == 'csv' or (not fmt and suffix == '.csv')) else '\t'
        with manifest.open('r', encoding='utf-8', newline='') as handle:
            first_line = ''
            while True:
                position = handle.tell()
                line = handle.readline()
                if not line:
                    break
                stripped = line.strip()
                if stripped and not stripped.startswith('#'):
                    first_line = stripped
                    handle.seek(position)
                    break
            if not first_line:
                return entries
            header_fields = [field.strip() for field in first_line.split(delimiter)]
            has_header = any(key in header_fields for key in path_keys)
            if has_header:
                reader = csv.DictReader(handle, delimiter=delimiter)
                for row in reader:
                    spec = None
                    for key in path_keys:
                        if key in row and row[key]:
                            spec = row[key]
                            break
                    if spec is None:
                        raise ValueError('Manifest row missing path column')
                    label = None
                    for key in label_keys:
                        if key in row and row[key] not in (None, ''):
                            label = row[key]
                            break
                    entries.append((spec, label))
            else:
                # Headerless ``path[,label]`` rows (legacy image manifests).
                handle.seek(0)
                for raw in handle:
                    line = raw.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = [part.strip() for part in line.split(delimiter)]
                    if not parts[0]:
                        raise ValueError('Manifest row missing path column')
                    label = parts[1] if len(parts) > 1 and parts[1] else None
                    entries.append((parts[0], label))
        return entries
    raise ValueError(f'Unsupported manifest format: {manifest.suffix}')


def build_member_lookup(names: Sequence[str]) -> Tuple[Dict[str, int], Dict[str, List[int]]]:
    """Build exact-name and basename lookup tables for member matching."""
    by_name: Dict[str, int] = {}
    by_basename: Dict[str, List[int]] = {}
    for index, name in enumerate(names):
        by_name[name] = index
        basename = name.rsplit('/', 1)[-1]
        by_basename.setdefault(basename, []).append(index)
    return by_name, by_basename


def match_manifest_spec(
    spec: str,
    by_name: Dict[str, int],
    by_basename: Dict[str, List[int]],
    names: Sequence[str],
) -> Optional[int]:
    """Match a manifest path spec against member names; None when absent."""
    normalized = normalize_manifest_spec(spec)
    if normalized in by_name:
        return by_name[normalized]
    parts = [part for part in normalized.split('/') if part]
    for start in range(1, len(parts)):
        candidate = '/'.join(parts[start:])
        if candidate in by_name:
            return by_name[candidate]
    basename = parts[-1] if parts else normalized
    candidates = by_basename.get(basename)
    if candidates and len(candidates) == 1:
        return candidates[0]
    if candidates:
        for index in candidates:
            member = names[index]
            if normalized.endswith('/' + member) or member.endswith('/' + normalized):
                return index
    return None
