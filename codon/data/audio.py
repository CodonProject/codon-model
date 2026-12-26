from codon import *

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
import csv
import json
import wave

from torch.utils.data import Dataset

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
            mel = mel_transform(waveform)
            mel = torch.log10(mel.clamp(min=1e-10))
        frames = mel.shape[-1]
        if frames < self.max_frames:
            mel = F.pad(mel, (0, self.max_frames - frames), value=float(torch.log10(torch.tensor(1e-10))))
        elif frames > self.max_frames:
            mel = mel[:, :self.max_frames]
        return mel.contiguous()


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


def _decode_wav_file(path: Path) -> Optional[Tuple[torch.Tensor, int]]:
    '''Decode PCM wav with stdlib wave. Returns None for unsupported formats.'''
    try:
        with wave.open(str(path), 'rb') as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, OSError):
        return None
    if width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(frames, dtype='<i2').astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        values = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int8).astype(np.int32) << 16)
        data = values.astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(frames, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        return None
    if channels > 1:
        data = data.reshape(-1, channels).T
    else:
        data = data.reshape(1, -1)
    return torch.from_numpy(data.copy()), int(rate)


def _load_audio_with_decoder(path: Path) -> Optional[Tuple[torch.Tensor, int]]:
    suffix = path.suffix.lower()
    if suffix == '.wav':
        decoded = _decode_wav_file(path)
        if decoded is not None:
            return decoded
    try:
        import soundfile as sf
        samples, rate = sf.read(str(path), dtype='float32', always_2d=True)
        return torch.from_numpy(samples.T.copy()), int(rate)
    except Exception:
        pass
    try:
        import torchaudio
        waveform, rate = torchaudio.load(str(path))
        return waveform.float(), int(rate)
    except Exception:
        pass
    try:
        import librosa
        samples, rate = librosa.load(str(path), sr=None, mono=False)
        waveform = torch.as_tensor(samples, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        return waveform, int(rate)
    except Exception:
        pass
    return None


def load_audio(
    path: Union[str, Path],
    sample_rate: Optional[int] = None,
    mono: bool = True,
) -> torch.Tensor:
    '''Load an audio file as float waveform tensor [C, T] in [-1, 1].'''
    path = Path(path)
    decoded = _load_audio_with_decoder(path)
    if decoded is None:
        raise RuntimeError(f'Failed to decode audio file: {path}')
    waveform, orig_sr = decoded
    waveform = _resample_waveform(waveform, orig_sr, sample_rate)
    waveform = _to_mono(waveform, mono=mono)
    return waveform.clamp(-1.0, 1.0).contiguous()


def _read_manifest(path: Path) -> List[Tuple[Path, Optional[Any]]]:
    suffix = path.suffix.lower()
    rows: List[Tuple[Path, Optional[Any]]] = []
    if suffix == '.jsonl':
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
    if suffix in ('.csv', '.tsv'):
        delimiter = ',' if suffix == '.csv' else '\t'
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
    ) -> None:
        self.path = Path(path)
        self.transforms = transforms
        self.sample_rate = sample_rate
        self.mono = bool(mono)
        self.return_path = bool(return_path)
        self.extensions = tuple(ext.lower() for ext in (extensions or AUDIO_EXTENSIONS))
        self.loader = loader or load_audio
        self.records: List[Tuple[Path, Optional[int]]] = []
        self.classes: Optional[List[str]] = list(classes) if classes is not None else None
        self._build_index(manifest_path)

    def _is_audio(self, path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in self.extensions

    def _build_index(self, manifest_path: Optional[Union[str, Path]]) -> None:
        root = self.path
        if manifest_path is not None:
            manifest = Path(manifest_path)
            rows = _read_manifest(manifest)
            self._index_manifest(rows)
            return
        if root.is_file():
            if self._is_audio(root):
                self.records.append((root, None))
                return
            rows = _read_manifest(root)
            self._index_manifest(rows)
            return
        if not root.is_dir():
            raise FileNotFoundError(f'Audio path does not exist: {root}')
        for manifest_name in ('manifest.csv', 'manifest.jsonl', 'manifest.tsv'):
            candidate = root / manifest_name
            if candidate.is_file():
                rows = _read_manifest(candidate)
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
            audio = self.loader(file, sample_rate=self.sample_rate, mono=self.mono)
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
            clone.classes = self.classes
            clone.records = self.records[shard_rank::world_size]
            shards.append(clone)
        return shards[rank]

    def summary(self) -> str:
        classes = len(self.classes) if self.classes else 0
        return f'AudioDataset(samples={len(self.records)}, classes={classes}, root={self.path})'
