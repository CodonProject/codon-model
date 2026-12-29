from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn.functional as F
import numpy as np
import math

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
import csv
import inspect
import io
import json
import wave

from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .archive import (
    ManifestMatcher,
    build_member_lookup,
    close_tar_readers,
    extract_archive,
    is_compressed_archive,
    iter_tar_members,
    list_tar_members,
    match_manifest_spec,
    member_matches_extensions,
    read_manifest_entries,
    read_tar_member,
    resolve_archive_paths,
)

AUDIO_EXTENSIONS = ('.wav', '.flac', '.ogg', '.mp3', '.m4a', '.aac', '.opus')


@dataclass
class AudioItem:
    '''One audio sample: waveform tensor [C, T] plus optional label/path metadata.'''

    audio: Any
    label: Any = None
    path: Optional[str] = None


class AudioToWaveform:
    '''Convert loaded waveform to mono/channel-first tensor with fixed sample length.

    Waveforms are expected to already be at ``sample_rate`` (configure
    ``AudioDataset(sample_rate=...)`` accordingly). Short clips are right padded
    with zeros, long clips are cropped (randomly when ``random_crop`` is True).
    Values are kept in [-1, 1].
    '''

    def __init__(
        self,
        sample_rate: int = 16000,
        duration: float = 1.0,
        mono: bool = True,
        random_crop: bool = False,
    ) -> None:
        if duration <= 0:
            raise ValueError(f'duration must be positive, got {duration}')
        if sample_rate <= 0:
            raise ValueError(f'sample_rate must be positive, got {sample_rate}')
        self.sample_rate = int(sample_rate)
        self.duration = float(duration)
        self.mono = bool(mono)
        self.random_crop = bool(random_crop)
        self.num_samples = max(1, int(round(self.sample_rate * self.duration)))

    def __call__(self, audio) -> torch.Tensor:
        waveform = audio if isinstance(audio, torch.Tensor) else torch.as_tensor(np.asarray(audio))
        waveform = waveform.detach().float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(f'Expected waveform [C, T] or [T], got shape {tuple(waveform.shape)}')
        if self.mono and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        length = waveform.shape[-1]
        if length < self.num_samples:
            waveform = F.pad(waveform, (0, self.num_samples - length))
        elif length > self.num_samples:
            if self.random_crop:
                start = int(torch.randint(0, length - self.num_samples + 1, (1,)).item())
            else:
                start = 0
            waveform = waveform[..., start:start + self.num_samples]
        return waveform.clamp(-1.0, 1.0)


class WaveformToMel:
    '''Waveform tensor -> Whisper-style log-mel spectrogram [num_mel_bins, max_frames].

    Requires torchaudio (lazy imported on first call). Output is padded/truncated
    to exactly ``max_frames`` frames using log10 silence (-10).
    '''

    def __init__(
        self,
        num_mel_bins: int = 80,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        max_frames: int = 3000,
    ) -> None:
        if num_mel_bins <= 0 or max_frames <= 0:
            raise ValueError('num_mel_bins and max_frames must be positive')
        if n_fft <= 0 or hop_length <= 0 or sample_rate <= 0:
            raise ValueError('n_fft, hop_length and sample_rate must be positive')
        self.num_mel_bins = int(num_mel_bins)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.max_frames = int(max_frames)
        self._mel = None
        self._mel_window = None
        self._mel_fb = None
        self._log_floor = float(math.log10(1e-10))

    def _get_mel(self):
        if self._mel is None:
            try:
                import torchaudio
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError('WaveformToMel requires torchaudio') from exc
            self._mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.num_mel_bins,
                power=2.0,
                mel_scale='slaney',
                norm='slaney',
            )
            self._mel_window = self._mel.spectrogram.window
            self._mel_fb = self._mel.mel_scale.fb
        return self._mel

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        waveform = audio if isinstance(audio, torch.Tensor) else torch.as_tensor(audio)
        waveform = waveform.float()
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)
        if waveform.ndim != 1:
            raise ValueError(f'Expected waveform [C, T] or [T], got shape {tuple(waveform.shape)}')
        mel_transform = self._get_mel()
        if mel_transform.sample_rate != self.sample_rate:
            raise ValueError('sample rate mismatch')
        with torch.no_grad():
            # Keep the public transform cached for configuration/introspection,
            # but run the equivalent STFT + filter-bank matmul directly to avoid
            # repeated Python module dispatch in the data-loading hot path.
            spectrum = torch.stft(
                waveform,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self._mel_window,
                center=True,
                pad_mode='reflect',
                normalized=False,
                onesided=True,
                return_complex=True,
            )
            mel = spectrum.abs().pow(2.0)
            mel = torch.matmul(mel.transpose(-1, -2), self._mel_fb).transpose(-1, -2)
            mel = torch.log10(mel.clamp(min=1e-10))
        frames = mel.shape[-1]
        if frames < self.max_frames:
            mel = F.pad(mel, (0, self.max_frames - frames), value=self._log_floor)
        elif frames > self.max_frames:
            mel = mel[:, :self.max_frames]
        return mel.contiguous()


def _decode_limit_from_transforms(transforms: Any) -> Optional[int]:
    '''Best-effort sample budget needed from the raw waveform.

    A fixed (non-random) ``AudioToWaveform`` as the first transform only ever
    reads the prefix of the waveform, so decoding more frames than this is
    wasted I/O/CPU work for trimmed long clips.
    '''
    if transforms is None:
        return None
    if isinstance(transforms, (list, tuple)):
        if not transforms:
            return None
        first = transforms[0]
    else:
        first = transforms
    if isinstance(first, AudioToWaveform) and not first.random_crop:
        return int(first.num_samples)
    return None


def _to_mono(waveform: torch.Tensor, mono: bool = True) -> torch.Tensor:
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError(f'Expected waveform [C, T] or [T], got shape {tuple(waveform.shape)}')
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.float()


def _resample_waveform(waveform: torch.Tensor, orig_sr: int, target_sr: Optional[int]) -> torch.Tensor:
    if target_sr is None or int(orig_sr) == int(target_sr):
        return waveform
    try:
        import torchaudio
        return torchaudio.functional.resample(waveform, int(orig_sr), int(target_sr))
    except ImportError:  # pragma: no cover - depends on environment
        length = waveform.shape[-1]
        new_length = max(1, int(round(length * float(target_sr) / float(orig_sr))))
        positions = torch.linspace(0, max(0, length - 1), new_length)
        left = positions.floor().long().clamp(0, max(0, length - 1))
        right = (left + 1).clamp(max=max(0, length - 1))
        weight = positions - left.float()
        return waveform[:, left] * (1.0 - weight) + waveform[:, right] * weight


def _decode_wav_file(
    source: Any,
    num_samples: Optional[int] = None,
    target_sample_rate: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, int]]:
    '''Decode PCM wav with stdlib wave. Returns None for unsupported formats.'''
    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            handle = wave.open(io.BytesIO(bytes(source)), 'rb')
        elif hasattr(source, 'read'):
            handle = wave.open(source, 'rb')
        else:
            handle = wave.open(str(source), 'rb')
        with handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            total_frames = handle.getnframes()
            read_frames = total_frames
            if num_samples is not None and (
                target_sample_rate is None or int(target_sample_rate) == int(rate)
            ):
                read_frames = min(total_frames, max(0, int(num_samples)))
            frames = handle.readframes(read_frames)
    except (wave.Error, OSError):
        return None
    if width == 1:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data -= 128.0
        data *= 1.0 / 128.0
    elif width == 2:
        data = np.frombuffer(frames, dtype='<i2').astype(np.float32)
        data *= 1.0 / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        values = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int8).astype(np.int32) << 16)
        data = values.astype(np.float32)
        data *= 1.0 / 8388608.0
    elif width == 4:
        data = np.frombuffer(frames, dtype='<i4').astype(np.float32)
        data *= 1.0 / 2147483648.0
    else:
        return None
    if channels > 1:
        data = np.ascontiguousarray(data.reshape(-1, channels).T)
    else:
        data = data.reshape(1, -1)
    return torch.from_numpy(data), int(rate)


def _load_audio_with_decoder(
    source: Any,
    name: Optional[str] = None,
    num_samples: Optional[int] = None,
    target_sample_rate: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, int]]:
    is_bytes = isinstance(source, (bytes, bytearray, memoryview))
    if is_bytes:
        payload = bytes(source)
        suffix = Path(name).suffix.lower() if name else ''
    else:
        suffix = Path(name).suffix.lower() if name else Path(str(source)).suffix.lower()
    if suffix == '.wav':
        decoded = _decode_wav_file(
            source, num_samples=num_samples, target_sample_rate=target_sample_rate
        )
        if decoded is not None:
            return decoded
    elif not suffix:
        decoded = _decode_wav_file(
            source, num_samples=num_samples, target_sample_rate=target_sample_rate
        )
        if decoded is not None:
            return decoded
    try:
        import soundfile as sf
        info_source = None
        limit = None
        if num_samples is not None and not hasattr(source, 'read'):
            info_source = io.BytesIO(payload) if is_bytes else str(source)
        if is_bytes:
            sf_source = io.BytesIO(payload)
        elif hasattr(source, 'read'):
            sf_source = source
        else:
            sf_source = str(source)
        if info_source is not None:
            try:
                info = sf.info(info_source)
                if target_sample_rate is None or int(target_sample_rate) == int(info.samplerate):
                    limit = min(int(info.frames), max(0, int(num_samples)))
            except Exception:
                limit = None
        if limit is not None:
            samples, rate = sf.read(sf_source, frames=limit, dtype='float32', always_2d=True)
        else:
            samples, rate = sf.read(sf_source, dtype='float32', always_2d=True)
        samples = np.ascontiguousarray(samples.T)
        return torch.from_numpy(samples), int(rate)
    except Exception:
        pass
    try:
        import torchaudio
        if is_bytes:
            waveform, rate = torchaudio.load(io.BytesIO(payload))
        elif hasattr(source, 'read'):
            waveform, rate = torchaudio.load(source)
        else:
            waveform, rate = torchaudio.load(str(source))
        return waveform.float(), int(rate)
    except Exception:
        pass
    try:
        import librosa
        if is_bytes:
            samples, rate = librosa.load(io.BytesIO(payload), sr=None, mono=False)
        elif hasattr(source, 'read'):
            samples, rate = librosa.load(source, sr=None, mono=False)
        else:
            samples, rate = librosa.load(str(source), sr=None, mono=False)
        waveform = torch.as_tensor(samples, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        return waveform, int(rate)
    except Exception:
        pass
    return None


def load_audio(
    path: Any,
    sample_rate: Optional[int] = None,
    mono: bool = True,
    name: Optional[str] = None,
    num_samples: Optional[int] = None,
) -> torch.Tensor:
    '''Load an audio file, bytes payload, or file-like object as [C, T] waveform.

    ``num_samples`` is an optional hint for the number of output samples the
    caller needs. Decoders may read only the required prefix (when no resampling
    is involved), which avoids decoding long clips that are immediately cropped.
    '''
    source: Any = path
    if isinstance(source, (bytes, bytearray, memoryview)):
        label = name or '<bytes>'
    elif hasattr(source, 'read'):
        label = name or getattr(source, 'name', '<stream>')
    else:
        source = Path(source)
        label = str(source)
    if num_samples is not None:
        num_samples = int(num_samples)
        if num_samples < 0:
            raise ValueError(f'num_samples must be non-negative, got {num_samples}')
    decoded = _load_audio_with_decoder(
        source,
        name=name,
        num_samples=num_samples,
        target_sample_rate=sample_rate,
    )
    if decoded is None:
        raise RuntimeError(f'Failed to decode audio file: {label}')
    waveform, orig_sr = decoded
    waveform = _resample_waveform(waveform, orig_sr, sample_rate)
    waveform = _to_mono(waveform, mono=mono)
    if num_samples is not None and waveform.shape[-1] > num_samples:
        waveform = waveform[..., :num_samples]
    return waveform.clamp(-1.0, 1.0).contiguous()


def _read_manifest(path: Path, manifest_format: Optional[str] = None) -> List[Tuple[Path, Optional[Any]]]:
    suffix = path.suffix.lower()
    rows: List[Tuple[Path, Optional[Any]]] = []
    fmt = (manifest_format or '').lower()
    if fmt in ('filelist', 'list', 'lst') or (not fmt and suffix in ('.lst', '.list', '.txt')):
        for spec, label in read_manifest_entries(path, manifest_format):
            audio_path = Path(spec)
            if not audio_path.is_absolute():
                audio_path = (path.parent / audio_path).resolve()
            rows.append((audio_path, label))
        return rows
    if suffix == '.jsonl' or fmt == 'jsonl':
        lines = path.read_text(encoding='utf-8').splitlines()
        for line in lines:
            if not line.strip():
                continue
            item = json.loads(line)
            audio = item.get('audio', item.get('path', item.get('file')))
            if audio is None:
                raise ValueError(f'Manifest line missing audio/path: {line!r}')
            audio_path = Path(audio)
            if not audio_path.is_absolute():
                audio_path = (path.parent / audio_path).resolve()
            rows.append((audio_path, item.get('label', item.get('class'))))
        return rows
    if suffix in ('.csv', '.tsv') or fmt in ('csv', 'tsv'):
        delimiter = ',' if (suffix == '.csv' or fmt == 'csv') else '\t'
        with path.open('r', encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            for item in reader:
                audio = item.get('audio', item.get('path', item.get('file')))
                if audio is None:
                    raise ValueError('Manifest row missing audio/path column')
                audio_path = Path(audio)
                if not audio_path.is_absolute():
                    audio_path = (path.parent / audio_path).resolve()
                rows.append((audio_path, item.get('label', item.get('class'))))
        return rows
    raise ValueError(f'Unsupported manifest format: {path.suffix}')


def collate_audio_items(batch: List[Any]) -> Any:
    '''Collate AudioItem dataclasses (None kept as None, paths kept as a list).'''
    if not batch:
        raise ValueError('empty batch')
    if not is_dataclass(batch[0]):
        from torch.utils.data._utils.collate import default_collate
        return default_collate(batch)
    item_type = type(batch[0])
    if not all(type(item) is item_type for item in batch):
        from torch.utils.data._utils.collate import default_collate
        return default_collate(batch)
    from torch.utils.data._utils.collate import default_collate
    result = {}
    for field in fields(item_type):
        values = [getattr(item, field.name) for item in batch]
        if all(value is None for value in values):
            result[field.name] = None
        elif all(isinstance(value, (str, Path)) for value in values):
            result[field.name] = [str(value) for value in values]
        else:
            try:
                result[field.name] = default_collate(values)
            except TypeError:
                result[field.name] = values
    return item_type(**result)


class AudioDataset(Dataset):
    '''Audio file dataset with class-folder / flat / manifest layouts.

    Directory layouts:
    - class folders: ``root/<class_name>/*.wav`` (labels are sorted class names or ``classes``)
    - flat directory: files directly under ``root`` (unlabeled unless manifest)
    - manifest: CSV/TSV/JSONL with at least an ``audio``/``path`` column and optional ``label``
    '''

    def __new__(cls, *args: Any, **kwargs: Any):
        if cls is AudioDataset:
            archive_keys = ('manifest_format', 'mode', 'cache_dir', 'skip_missing')
            extra = {key: kwargs[key] for key in archive_keys if key in kwargs}
            core_kwargs = {key: value for key, value in kwargs.items() if key not in archive_keys}
            try:
                bound = inspect.signature(cls.__init__).bind_partial(None, *args, **core_kwargs)
                arguments = bound.arguments
            except TypeError:
                arguments = {}
            path = arguments.get('path')
            if path is not None:
                archives = resolve_archive_paths(path)
                if archives is not None:
                    tar_kwargs = {
                        key: value
                        for key, value in arguments.items()
                        if key not in ('self', 'path')
                    }
                    tar_kwargs.update(extra)
                    return TarAudioDataset(archives, **tar_kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        path: Union[str, Path],
        transforms: Optional[Any] = None,
        sample_rate: Optional[int] = None,
        mono: bool = True,
        extensions: Optional[Sequence[str]] = None,
        classes: Optional[List[str]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        return_path: bool = False,
        loader: Optional[Any] = None,
        manifest_format: Optional[str] = None,
    ) -> None:
        self.path = Path(path)
        self.transforms = transforms
        self.sample_rate = sample_rate
        self.mono = bool(mono)
        self.return_path = bool(return_path)
        self.extensions = tuple(ext.lower() for ext in (extensions or AUDIO_EXTENSIONS))
        self.loader = loader or load_audio
        self._decode_samples = (
            _decode_limit_from_transforms(self.transforms)
            if self.loader is load_audio
            else None
        )
        self.manifest_format = manifest_format
        self.records: List[Tuple[Path, Optional[int]]] = []
        self.classes: Optional[List[str]] = list(classes) if classes is not None else None
        self._build_index(manifest_path)

    def _is_audio(self, path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in self.extensions

    def _build_index(self, manifest_path: Optional[Union[str, Path]]) -> None:
        root = self.path
        if manifest_path is not None:
            manifest = Path(manifest_path)
            rows = _read_manifest(manifest, self.manifest_format)
            self._index_manifest(rows)
            return
        if root.is_file():
            if self._is_audio(root):
                self.records.append((root, None))
                return
            rows = _read_manifest(root, self.manifest_format)
            self._index_manifest(rows)
            return
        if not root.is_dir():
            raise FileNotFoundError(f'Audio path does not exist: {root}')
        for manifest_name in ('manifest.csv', 'manifest.jsonl', 'manifest.tsv'):
            candidate = root / manifest_name
            if candidate.is_file():
                rows = _read_manifest(candidate, self.manifest_format)
                self._index_manifest(rows)
                return
        subdirs = [d for d in sorted(root.iterdir()) if d.is_dir()]
        class_dirs = [d for d in subdirs if any(self._is_audio(f) for f in d.rglob('*'))]
        if class_dirs:
            if self.classes is None:
                self.classes = [d.name for d in class_dirs]
            else:
                class_dirs = [root / name for name in self.classes if (root / name).is_dir()]
            for index, class_dir in enumerate(class_dirs):
                for file in sorted(class_dir.rglob('*')):
                    if self._is_audio(file):
                        self.records.append((file, index))
            return
        files = [f for f in sorted(root.rglob('*')) if self._is_audio(f)]
        if not files:
            raise ValueError(f'No audio files found under {root}')

        def _sort_key(file: Path):
            label = file.parent.name if file.parent != root else ''
            return (0 if label == '' else 1, label, file.name)

        for file in sorted(files, key=_sort_key):
            self.records.append((file, None))

    def _index_manifest(self, rows: List[Tuple[Path, Optional[Any]]]) -> None:
        labels: List[Optional[Any]] = [label for _, label in rows]
        if any(label is not None for label in labels):
            if self.classes is None:
                unique = sorted({str(label) for label in labels if label is not None})
                self.classes = unique
            mapping = {name: index for index, name in enumerate(self.classes)}
            for file, label in rows:
                if label is None:
                    index = None
                elif isinstance(label, int) and not isinstance(label, bool):
                    index = int(label)
                else:
                    key = str(label)
                    if key not in mapping:
                        mapping[key] = len(mapping)
                        self.classes.append(key)
                    index = mapping[key]
                self.records.append((file, index))
        else:
            for file, _ in rows:
                self.records.append((file, None))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> AudioItem:
        file, label = self.records[index]
        if self.loader is load_audio:
            audio = self.loader(
                file,
                sample_rate=self.sample_rate,
                mono=self.mono,
                num_samples=self._decode_samples,
            )
        else:
            try:
                audio = self.loader(file, sample_rate=self.sample_rate, mono=self.mono)
            except TypeError:
                audio = self.loader(str(file))
        if self.transforms is not None:
            if callable(self.transforms):
                audio = self.transforms(audio)
            else:
                for transform in self.transforms:
                    audio = transform(audio)
        return AudioItem(audio=audio, label=label, path=str(file) if self.return_path else None)

    def split(self, rank: int, world_size: int) -> List['AudioDataset']:
        '''Split into ``world_size`` disjoint dataset views (for DDP / sharding).'''
        if world_size <= 0:
            raise ValueError('world_size must be positive')
        if not 0 <= rank < world_size:
            raise ValueError(f'rank must be in [0, {world_size}), got {rank}')
        shards = []
        for shard_rank in range(world_size):
            clone = object.__new__(AudioDataset)
            clone.path = self.path
            clone.transforms = self.transforms
            clone.sample_rate = self.sample_rate
            clone.mono = self.mono
            clone.return_path = self.return_path
            clone.extensions = self.extensions
            clone.loader = self.loader
            clone._decode_samples = self._decode_samples
            clone.manifest_format = self.manifest_format
            clone.classes = self.classes
            clone.records = self.records[shard_rank::world_size]
            shards.append(clone)
        return shards[rank]

    def summary(self) -> str:
        classes = len(self.classes) if self.classes else 0
        return f'AudioDataset(samples={len(self.records)}, classes={classes}, root={self.path})'


def _strip_common_archive_root(names: Sequence[str]) -> List[str]:
    parts = [name.split('/') for name in names]
    if names and all(len(item) >= 2 for item in parts):
        first = parts[0][0]
        if all(item[0] == first for item in parts):
            return ['/'.join(item[1:]) for item in parts]
    return list(names)


def _archive_member_labels(members: Sequence[Tuple[Path, str, Optional[Path]]]) -> List[Optional[str]]:
    by_archive: Dict[Path, List[int]] = {}
    for index, (archive, _, _) in enumerate(members):
        by_archive.setdefault(archive, []).append(index)
    labels: List[Optional[str]] = [None] * len(members)
    for archive, indices in by_archive.items():
        names = [members[index][1] for index in indices]
        stripped = _strip_common_archive_root(names)
        for index, name in zip(indices, stripped):
            parent = name.rsplit('/', 1)[0] if '/' in name else ''
            labels[index] = parent or None
    return labels


def _resolve_audio_labels(
    labels: Sequence[Optional[Any]],
    classes: Optional[Sequence[Any]],
) -> Tuple[List[Optional[int]], Optional[List[str]]]:
    has_labels = any(label is not None for label in labels)
    if classes is None:
        resolved_classes = sorted({str(label) for label in labels if label is not None}) if has_labels else None
    else:
        resolved_classes = [str(name) for name in classes]
    mapping = {
        str(name): index for index, name in enumerate(resolved_classes or [])
    }
    result: List[Optional[int]] = []
    for label in labels:
        if label is None:
            result.append(None)
        elif isinstance(label, int) and not isinstance(label, bool):
            result.append(int(label))
        else:
            key = str(label)
            if resolved_classes is None:
                resolved_classes = []
                mapping = {}
            if key not in mapping:
                mapping[key] = len(resolved_classes)
                resolved_classes.append(key)
            result.append(mapping[key])
    return result, resolved_classes


def _materialize_archive_members(
    archives: Sequence[Path],
    mode: str,
    cache_dir: Optional[Union[str, Path]],
    extensions: Sequence[str],
    force_extract: bool = False,
) -> List[Tuple[Path, str, Optional[Path]]]:
    members: List[Tuple[Path, str, Optional[Path]]] = []
    for archive in archives:
        if mode == 'auto':
            actual = 'extract' if (force_extract or is_compressed_archive(archive)) else 'direct'
        else:
            actual = mode
        if actual == 'direct':
            if is_compressed_archive(archive):
                raise ValueError(
                    f'direct archive mode requires an uncompressed .tar archive: {archive}'
                )
            for name, _ in list_tar_members(archive, extensions):
                members.append((Path(archive), name, None))
        else:
            root = extract_archive(archive, cache_dir=cache_dir, extensions=extensions)
            for path in sorted(root.rglob('*')):
                if not path.is_file():
                    continue
                relative = path.relative_to(root).as_posix()
                if not member_matches_extensions(relative, extensions):
                    continue
                members.append((Path(archive), relative, path))
    return members


class TarAudioDataset(Dataset):
    '''Map-style audio dataset backed by one or more TAR/TAR.GZ archives.

    ``mode='auto'`` reads plain ``.tar`` directly and extracts compressed
    archives into a shared on-disk cache; ``mode='extract'`` always extracts
    and ``mode='direct'`` seeks directly inside an uncompressed ``.tar``.
    Items expose ``path`` as the member path inside the archive.
    '''

    def __init__(
        self,
        path: Any,
        transforms: Optional[Any] = None,
        sample_rate: Optional[int] = None,
        mono: bool = True,
        extensions: Optional[Sequence[str]] = None,
        classes: Optional[List[str]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        return_path: bool = False,
        loader: Optional[Any] = None,
        manifest_format: Optional[str] = None,
        mode: str = 'auto',
        cache_dir: Optional[Union[str, Path]] = None,
        skip_missing: bool = True,
    ) -> None:
        if mode not in ('auto', 'extract', 'direct'):
            raise ValueError(f'mode must be auto, extract or direct, got {mode!r}')
        archives = resolve_archive_paths(path)
        if not archives:
            raise ValueError(f'No archive inputs resolved from: {path!r}')
        if loader is not None and loader is not load_audio:
            if mode == 'direct':
                raise ValueError('custom loader is not supported in direct archive mode; use extract mode')
            if mode == 'auto':
                mode = 'extract'
        self.path: Any = archives[0] if len(archives) == 1 else list(archives)
        self.archives = list(archives)
        self.transforms = transforms
        self.sample_rate = sample_rate
        self.mono = bool(mono)
        self.return_path = bool(return_path)
        self.extensions = tuple(str(ext).lower() for ext in (extensions or AUDIO_EXTENSIONS))
        self.loader = loader or load_audio
        self._decode_samples = (
            _decode_limit_from_transforms(self.transforms)
            if self.loader is load_audio
            else None
        )
        self.mode = mode
        self.cache_dir = cache_dir
        self.skip_missing = bool(skip_missing)
        self.manifest_format = manifest_format
        self._classes: Optional[List[str]] = None

        force_extract = self.loader is not load_audio
        members = _materialize_archive_members(
            self.archives, mode, cache_dir, self.extensions, force_extract=force_extract
        )
        if not members:
            raise FileNotFoundError(
                f'No audio members with extensions {self.extensions} found in archives: {self.archives}'
            )

        if manifest_path is not None:
            entries = read_manifest_entries(Path(manifest_path), manifest_format)
            names = [member for _, member, _ in members]
            by_name, by_basename = build_member_lookup(names)
            ordered: List[Tuple[Path, str, Optional[Path], Any]] = []
            for spec, label in entries:
                position = match_manifest_spec(str(spec), by_name, by_basename, names)
                if position is None:
                    if skip_missing:
                        continue
                    raise FileNotFoundError(
                        f'Manifest entry not found in archives: {spec!r}'
                    )
                archive, member, local = members[position]
                ordered.append((archive, member, local, label))
            labels = [item[3] for item in ordered]
            resolved_labels, resolved_classes = _resolve_audio_labels(labels, classes)
            self.records = [
                (archive, member, local, label)
                for (archive, member, local, _), label in zip(ordered, resolved_labels)
            ]
            self._classes = resolved_classes
        else:
            labels = _archive_member_labels(members)
            resolved_labels, resolved_classes = _resolve_audio_labels(labels, classes)
            self.records = [
                (archive, member, local, label)
                for (archive, member, local), label in zip(members, resolved_labels)
            ]
            self._classes = resolved_classes

    @property
    def classes(self) -> Optional[List[str]]:
        return list(self._classes) if self._classes is not None else None

    def __len__(self) -> int:
        return len(self.records)

    def _load_record(self, archive: Path, member: str, local: Optional[Path]) -> Any:
        if self.loader is load_audio:
            if local is not None:
                return load_audio(
                    local,
                    sample_rate=self.sample_rate,
                    mono=self.mono,
                    name=member,
                    num_samples=self._decode_samples,
                )
            payload = read_tar_member(archive, member)
            return load_audio(
                payload,
                sample_rate=self.sample_rate,
                mono=self.mono,
                name=member,
                num_samples=self._decode_samples,
            )
        if local is None:
            raise RuntimeError('direct archive mode cannot stream to a custom loader')
        try:
            return self.loader(local, sample_rate=self.sample_rate, mono=self.mono)
        except TypeError:
            return self.loader(str(local))

    def __getitem__(self, index: int) -> AudioItem:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f'Index {index} out of range (0-{len(self) - 1})')
        archive, member, local, label = self.records[index]
        audio = self._load_record(archive, member, local)
        if self.transforms is not None:
            if callable(self.transforms):
                audio = self.transforms(audio)
            else:
                for transform in self.transforms:
                    audio = transform(audio)
        return AudioItem(
            audio=audio,
            label=label,
            path=member if self.return_path else None,
        )

    @property
    def labels(self) -> List[Optional[int]]:
        return [record[3] for record in self.records]

    def split(self, rank: int, world_size: int) -> 'TarAudioDataset':
        if world_size <= 0:
            raise ValueError('world_size must be positive')
        if not 0 <= rank < world_size:
            raise ValueError(f'rank must be in [0, {world_size}), got {rank}')
        view = object.__new__(TarAudioDataset)
        view.__dict__.update(self.__dict__)
        view.records = self.records[rank::world_size]
        return view

    def summary(self) -> str:
        classes = len(self._classes) if self._classes else 0
        return (
            f'TarAudioDataset(mode={self.mode}, samples={len(self.records)}, '
            f'classes={classes}, archives={len(self.archives)})'
        )

    def close(self) -> None:
        close_tar_readers()

    def __enter__(self) -> 'TarAudioDataset':
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


class TarAudioIterableDataset(IterableDataset):
    '''Single-pass streaming audio dataset over TAR/TAR.GZ archives.

    Each DataLoader worker iterates a disjoint subset of archives.  Compressed
    archives are decompressed exactly once and never written to disk.
    '''

    def __init__(
        self,
        path: Any,
        transforms: Optional[Any] = None,
        sample_rate: Optional[int] = None,
        mono: bool = True,
        extensions: Optional[Sequence[str]] = None,
        classes: Optional[List[str]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        return_path: bool = False,
        loader: Optional[Any] = None,
        manifest_format: Optional[str] = None,
        skip_missing: bool = True,
        shuffle_buffer: int = 0,
        seed: Optional[int] = None,
    ) -> None:
        archives = resolve_archive_paths(path)
        if not archives:
            raise ValueError(f'No archive inputs resolved from: {path!r}')
        self.path: Any = archives[0] if len(archives) == 1 else list(archives)
        self.archives = list(archives)
        self.transforms = transforms
        self.sample_rate = sample_rate
        self.mono = bool(mono)
        self.return_path = bool(return_path)
        self.extensions = tuple(str(ext).lower() for ext in (extensions or AUDIO_EXTENSIONS))
        self.loader = loader or load_audio
        self._decode_samples = (
            _decode_limit_from_transforms(self.transforms)
            if self.loader is load_audio
            else None
        )
        self.manifest_format = manifest_format
        self.skip_missing = bool(skip_missing)
        self.shuffle_buffer = max(0, int(shuffle_buffer))
        self.seed = seed
        self._matcher: Optional[ManifestMatcher] = None
        self._label_map: Dict[str, int] = {}
        if manifest_path is not None:
            entries = read_manifest_entries(Path(manifest_path), manifest_format)
            self._matcher = ManifestMatcher(entries)
            if classes is None:
                resolved_classes = sorted({
                    str(label) for _, label in entries if label is not None
                })
            else:
                resolved_classes = [str(name) for name in classes]
            self._classes: Optional[List[str]] = resolved_classes
            self._label_map = {
                name: index for index, name in enumerate(resolved_classes)
            }
        else:
            self._classes = [str(name) for name in classes] if classes is not None else None
            if classes is not None:
                self._label_map = {
                    name: index for index, name in enumerate(self._classes or [])
                }

    @property
    def classes(self) -> Optional[List[str]]:
        return list(self._classes) if self._classes is not None else None

    def _decode(self, payload: bytes, member: str) -> Any:
        if self.loader is load_audio:
            audio = load_audio(
                payload,
                sample_rate=self.sample_rate,
                mono=self.mono,
                name=member,
                num_samples=self._decode_samples,
            )
        else:
            try:
                audio = self.loader(payload, sample_rate=self.sample_rate, mono=self.mono)
            except TypeError:
                audio = self.loader(payload)
        if self.transforms is not None:
            if callable(self.transforms):
                audio = self.transforms(audio)
            else:
                for transform in self.transforms:
                    audio = transform(audio)
        return audio

    def _map_manifest_label(self, label: Any) -> Optional[int]:
        if label is None:
            return None
        if isinstance(label, int) and not isinstance(label, bool):
            return int(label)
        return self._label_map.get(str(label))

    def _member_label(self, member: str) -> Optional[Any]:
        if self._matcher is not None:
            raw = self._matcher.match(member)
            if raw is ManifestMatcher.MISSING:
                return None
            return self._map_manifest_label(raw)
        parent = member.rsplit('/', 1)[0] if '/' in member else ''
        label: Optional[Any] = parent or None
        if label is None:
            return None
        if self._label_map:
            return self._label_map.get(str(label))
        return label

    def __iter__(self):
        worker = get_worker_info()
        if worker is None:
            archives = self.archives
            worker_id = 0
        else:
            archives = self.archives[worker.id::worker.num_workers]
            worker_id = worker.id
        import random
        rng = random.Random(
            (self.seed if self.seed is not None else 0) + worker_id * 1000003
        )
        buffer: List[AudioItem] = []

        def _yield_items():
            for archive in archives:
                for member, payload in iter_tar_members(archive, self.extensions):
                    if self._matcher is not None:
                        raw_label = self._matcher.match(member)
                        if raw_label is ManifestMatcher.MISSING:
                            continue
                        label = self._map_manifest_label(raw_label)
                    else:
                        label = self._member_label(member)
                    audio = self._decode(payload, member)
                    item = AudioItem(
                        audio=audio,
                        label=label,
                        path=member if self.return_path else None,
                    )
                    if self.shuffle_buffer <= 0:
                        yield item
                    else:
                        buffer.append(item)
                        if len(buffer) >= self.shuffle_buffer:
                            index = rng.randrange(len(buffer))
                            yield buffer.pop(index)

        yield from _yield_items()
        while buffer:
            index = rng.randrange(len(buffer))
            yield buffer.pop(index)
