# Dataset Documentation

## Overview

Codon provides flexible dataset classes for various data formats and access patterns.

## Base Classes

### CodonDataset

Base class for map-style datasets.

```python
class CodonDataset(CodonBasicDataset):
    @property
    def row(self) -> int
    
    def __len__(self) -> int
    def __getitem__(self, idx: Any) -> Any
    
    def compose(
        self,
        collate_fn: Optional[Callable] = None,
        shuffle: bool = False,
        seed: Optional[int] = None,
        seek: int = 0
    ) -> TorchDatasetWrapper
```

#### Example Usage

```python
from codon.utils.data import CodonDataset

class MyDataset(CodonDataset):
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

dataset = MyDataset([1, 2, 3, 4, 5])
wrapper = dataset.compose(shuffle=True)
dataloader = wrapper.loader(batch_size=2)
```

---

### CodonIterableDataset

Base class for iterable-style datasets.

```python
class CodonIterableDataset(CodonBasicDataset):
    def iter_from(self, offset: int) -> Iterator[Any]
    def __iter__(self) -> Iterator[Any]
    
    def compose(
        self,
        collate_fn: Optional[Callable] = None,
        seek: int = 0
    ) -> TorchIterableDatasetWrapper
```

---

## Flat File Datasets

### FlatDataset

Dataset for JSONL, CSV, Parquet files.

#### Constructor

```python
FlatDataset(
    path: str,
    in_memory: bool = False,
    shuffle: bool = False,
    exclude: Optional[Dict[str, Any]] = None,
    dataset_type: str = 'auto',
    clean_kwargs: Optional[Dict[str, Any]] = None
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| path | str | - | File path (.jsonl, .csv, .parquet) |
| in_memory | bool | False | Load all into memory |
| shuffle | bool | False | Shuffle access order |
| exclude | dict | None | Drop rows whose field equals a given value (or any of a list of values), e.g. `{'source': 'books'}`. Applies to in-memory files and lazy JSONL/Parquet; lazy CSV requires `in_memory=True` |
| dataset_type | str | `'auto'` | Text-cleaning recipe. `'auto'` detects TinyCorpus by path name or its `uid / content / lang / source` schema and cleans `content` on read; `'tiny_corpus'` forces it, `'none'` disables it |
| clean_kwargs | dict | None | Overrides for `clean_tiny_corpus`: `unescape`, `detokenize`, `dash_scope` |

#### Example Usage

```python
from codon.data import FlatDataset

# JSONL dataset
dataset = FlatDataset('data.jsonl', in_memory=True)
row = dataset[0]  # Returns dict
print(row.keys())

# Skip rows by field value
filtered = FlatDataset('data.parquet', exclude={'source': 'books'})

# Access column
text_column = dataset['text']  # Returns FlatColumnDataset

# Create DataLoader
wrapper = dataset.compose(shuffle=True)
loader = wrapper.loader(batch_size=32)
```

---

### TextFileDataset

Tokenize plain-text files or Parquet shards into sequence segments for language-model training.

```python
from codon.data import TextFileDataset

dataset = TextFileDataset(
    'D:/Datasets/TinyCorpus',          # a .parquet file or a directory of shards / *.txt
    tokenizer=tokenizer,               # PackedTokenizer-like
    seq_len=512,
)
```

`TextFileDataset` and `FlatDataset` detect TinyCorpus automatically (path name or the
`uid / content / lang / source` columns) and clean text on read with
`codon.data.clean_tiny_corpus`: HTML entity decoding, English detokenisation, CJK dash
normalisation, removal of spaces between CJK characters and space-run collapsing. Pass
`dataset_type='none'` to read the raw text, or `dataset_type='tiny_corpus'` to force
cleaning for a renamed source; `clean_kwargs` exposes the knobs `unescape`, `detokenize`
and `dash_scope`. Because WMT rows are cleaned in place, they no longer need to be excluded.

`exclude` remains available for other row filters and is evaluated before tokenization:
only the exclude columns are read up front in lazy mode, and excluded rows never consume
tokenizer time or sequence slots. Similarly named fields that are not present in a shard
raise `ValueError`. Both `exclude` and `dataset_type` are preserved in `state_dict()`.

---

### FlatColumnDataset

Access a single column as a dataset.

```python
from codon.utils.data import FlatDataset

dataset = FlatDataset('data.jsonl')
texts = dataset['text']  # Get text column

# 列视图、映射视图与嵌套 FlatDataset 均遵循父数据集的访问顺序（含 shuffle）

for text in texts:
    print(text)
```

---

### MappedFlatDataset

Apply transformation to rows.

```python
from codon.utils.data import FlatDataset, MappedFlatDataset

def transform(row):
    return {
        'input': row['text'].lower(),
        'label': row['category']
    }

dataset = FlatDataset('data.jsonl')
mapped = MappedFlatDataset(dataset, transform, in_memory=True)
```

---

## Image Datasets

All image datasets return an `ImageDatasetItem`:

| field | meaning |
| --- | --- |
| `image` | the decoded (and possibly transformed) image; a `[N, C, H, W]` tensor or a list when a row carries several images |
| `label` | class index, raw label, label vector, or `None` |
| `path` | file path (`ImageDataset` with `return_path=True`) or the `path_key` column |
| `row` | row/sample number in the source data, absolute even for a `split()` view |
| `parquet_path` | the shard a row came from |
| `key`, `sub_index`, `image_keys` | which image column(s) produced the images |

Shared helpers: `load_image(cell)` decodes bytes / struct / path / URL, and
`is_image_payload` / `is_image_reference` / `image_cell_values` /
`image_cell_kind` are the building blocks used by column detection. All three
datasets share the same training helpers: `split(rank, world_size)`,
`prefetch()`, `get_statistics()`, `sample_weights()`, `collate_dict()`,
`summary()`, `state_dict()` / `load_state_dict()`, and DataLoader batching via
`compose().loader(...)`.

### ImageDataset

Dataset over image files on disk. The layout is auto-detected: `root/class/*.jpg`
labels by folder (`ImageFolder` style), a flat folder yields unlabeled samples, and
a file, a glob, or a list of files/directories all work. Pass several class
directories (`['data/cats', 'data/dogs']`) and they become the classes themselves.

#### Constructor

```python
ImageDataset(
    path: Union[str, Path, Sequence[Union[str, Path]]],
    transforms: Optional[Compose] = None,
    extensions: Optional[Tuple[str, ...]] = None,
    loader: Optional[Callable] = None,
    return_path: bool = False,
    manifest_path: Optional[Union[str, Path]] = None,
    cache_metadata: bool = False,
    classes: Optional[Sequence[Any]] = None,
    in_memory: bool = False,
    num_threads: int = 16,
    verify: bool = False
)
```

* `path` — directory, single image, glob pattern, or a sequence of those.
* `manifest_path` — CSV of `path,label` pairs; relative paths resolve against
  `path` when it is a directory, otherwise against the manifest itself. Blank
  lines, `#` comments, and rows without a label are supported.
* `cache_metadata` — index paths, sizes, and mtimes once and cache them to
  `.codon_image_cache.pkl`; a changed file *and* an added or removed file both
  invalidate it.
* `classes` — explicit class list, which overrides the discovered order; labels
  matching a name are mapped to its index.
* `in_memory` — decode, transform, and keep every image (small datasets only).
* `num_threads` — threads used by `prefetch()`, `verify()`, `get_statistics()`.
* `verify` — open every file once at initialization; `verify()` returns
  `[(path, error), ...]` for the unreadable ones.

`get_statistics()` reports the 0-1 scale used by `Normalize`; pass
`scale='byte'` for 0-255. Statistics ignore `transforms` and measure raw pixels.

#### Example Usage

```python
from codon.data import ImageDataset
from torchvision.transforms import Compose, Resize, ToTensor

transforms = Compose([Resize((224, 224)), ToTensor()])

dataset = ImageDataset(
    path='./images/',                # class folders are detected
    transforms=transforms,
    cache_metadata=True,
)

item = dataset[0]
print(item.image.shape, item.label, item.row)   # torch.Size([3, 224, 224]) 0 0

print(dataset.classes, dataset.num_classes)     # ['cats', 'dogs'] 2
print(dataset.labels)                           # per-sample labels
print(dataset.get_image(0).size)                # (W, H), no transforms
print(dataset.with_path(0).path)                # path regardless of return_path
print(dataset.summary())                        # samples, labeled, classes, ...
stats = dataset.get_statistics(sample_size=1000)
print(stats['mean'], stats['std'])
```

Helpers for training:

```python
dataset.prefetch()                               # decode ahead, warm the page cache
shard = dataset.split(rank=0, world_size=8)      # this rank's samples
loader = dataset.compose(collate_fn=dataset.collate_dict()).loader(
    batch_size=32, shuffle=True, num_workers=8,
)
for batch in loader:
    images = batch['image']                      # [32, 3, 224, 224]
    labels = batch['label']                      # [32]
```

Other forms:

```python
ImageDataset('data/**/*.jpg')                    # glob
ImageDataset(['data/cats', 'data/dogs'])         # one class per directory
ImageDataset('data', manifest_path='labels.csv') # CSV of path,label
ImageDataset('data', extensions=('.png',))       # restrict extensions
ImageDataset('data', classes=['dogs', 'cats'])   # explicit class order
```

`state_dict()` / `load_state_dict()` round-trip the index and label mapping, and
the dataset is picklable for DataLoader workers.

---

### TarImageDataset

Map-style dataset for images stored in TAR archives (`.tar`, `.tar.gz` /
`.tgz`, `.tar.bz2`, `.tar.xz`). The constructor accepts the same layout options
as `ImageDataset`; archive members are labelled from manifest entries or their
class-like parent directories, and item paths are member names inside the
archive.

```python
from codon.data import TarImageDataset

dataset = TarImageDataset(
    path='images.tar',
    transforms=transforms,
    manifest_path='images.csv',   # optional: image,path,label style manifest
    return_path=True,
)
item = dataset[0]
print(item.image.shape, item.label, item.path)   # member path
```

#### Archive access modes

| `mode` | Behaviour |
| --- | --- |
| `'auto'` (default) | Plain `.tar` archives are read directly (random access); compressed archives are extracted once into a shared cache. A custom `loader` forces extraction. |
| `'direct'` | Random access directly inside an uncompressed `.tar` (not valid for compressed archives or custom loaders). |
| `'extract'` | Extract into the cache and decode extracted files. |

Compressed archives are not seekable, so extraction is cached under
`<archive dir>/.codon_cache/archives/<name>-<hash>/` (override with
`cache_dir=`). The cache key includes the archive path, size, mtime and
extension filter, so replaced/updated archives invalidate it automatically.
Extraction is guarded by a lock file and is atomic across workers/ranks.

Manifest paths are matched against member names by exact path, trailing path
suffix, or a unique basename — so relative/prefixed manifests and Wenet-style
file lists work. Missing members are skipped by default (`skip_missing=True`);
set `skip_missing=False` to raise `FileNotFoundError` instead.

`ImageDataset(path)` automatically detects archive inputs and returns a
`TarImageDataset`, so existing dataset pipelines can read `.tar`/`.tar.gz`
directly:

```python
from codon.data import ImageDataset

dataset = ImageDataset('./data/images.tar.gz', transforms=transforms)
print(type(dataset))   # TarImageDataset
```

Supported constructor arguments:

```python
TarImageDataset(
    path=None,                    # archive, archive dir, glob, or sequence
    transforms=None,
    extensions=None,              # default: .jpg/.jpeg/.png/.bmp/.webp
    loader=None,
    return_path=False,
    manifest_path=None,
    cache_metadata=False,
    classes=None,
    in_memory=False,
    num_threads=16,
    verify=False,
    manifest_format=None,         # 'csv' / 'tsv' / 'jsonl' / 'filelist'
    mode='auto',                  # 'auto' / 'extract' / 'direct'
    cache_dir=None,
    skip_missing=True,
    tar_path=None,                # alias of path
)
```

`tar_path=` is accepted as an alias of `path=`. `summary()`, `split()`,
`verify()`, `get_image()`, `with_path()`, `collate_dict()` and DataLoader usage
follow the `ImageDataset` conventions. Call `close()` (or use the dataset as a
context manager) when finished with direct-mode archives to release cached TAR
handles.

### TarAudioDataset / TarAudioIterableDataset

Audio archives use the same archive helpers and cache/mode semantics:

```python
from codon.data.audio import (
    AudioDataset, AudioToWaveform, TarAudioDataset, TarAudioIterableDataset,
)

# Map-style random access; AudioDataset auto-detects archives as well.
dataset = AudioDataset(
    './data/audio.tar.gz',
    sample_rate=16000,
    transforms=AudioToWaveform(sample_rate=16000, duration=1.0),
    manifest_path='./data/items.lst',   # Wenet-style file list works
)

# Single-pass streaming over compressed archives (no disk extraction):
stream = TarAudioIterableDataset(
    './data/audio.tar.gz',
    sample_rate=16000,
    transforms=AudioToWaveform(sample_rate=16000, duration=1.0),
    shuffle_buffer=256,
)
for item in stream:
    ...
```

```python
TarAudioDataset(
    path,                          # archive, archive dir, glob, or sequence
    transforms=None,
    sample_rate=None,
    mono=True,
    extensions=None,               # default audio extensions
    classes=None,
    manifest_path=None,
    return_path=False,
    loader=None,
    manifest_format=None,          # 'csv' / 'tsv' / 'jsonl' / 'filelist'
    mode='auto',                   # 'auto' / 'extract' / 'direct'
    cache_dir=None,
    skip_missing=True,
)

TarAudioIterableDataset(
    path, transforms=None, sample_rate=None, mono=True, extensions=None,
    classes=None, manifest_path=None, return_path=False, loader=None,
    manifest_format=None, skip_missing=True, shuffle_buffer=0, seed=None,
)
```

`TarAudioDataset` accepts `manifest_path` / `manifest_format`, `classes`,
`mode`, `cache_dir`, `skip_missing`, `return_path=True` (returns archive member
paths), and can be constructed directly or through `AudioDataset(archive, ...)`.
`TarAudioIterableDataset` decompresses each archive once, splits archives across
DataLoader workers, and supports `shuffle_buffer` for streaming shuffles. Both
support CSV/TSV/JSONL lists and whitespace-delimited file lists whose rows may
contain `utt_id wav_path txt_path` (the first media-like path is used; missing
members are skipped).

Audio loading uses prefix decoding when a fixed-length waveform transform is
present: `AudioDataset` / `TarAudioDataset` / `TarAudioIterableDataset` detect a
non-random-crop `AudioToWaveform` as the first transform and pass
`num_samples=...` to `load_audio` (or to the archive decoder). WAV and soundfile
backends then read only the needed prefix when no resampling is required; if
resampling is needed the full waveform is decoded and the tensor is trimmed after
resampling. `WaveformToMel` caches the STFT window and mel filter bank and runs
the equivalent STFT + matmul directly (same result as torchaudio
`MelSpectrogram`), avoiding repeated transform dispatch in the hot path.

---

### ParquetImageDataset

Dataset for images stored in one or more Parquet shards. Only the row group that
contains the requested row is read, so multi-GB shards stay usable without
preloading them.

An image cell may hold:

* raw encoded bytes (`binary`) with a PNG/JPEG/WebP payload,
* a `struct` with `bytes` / `path` fields (the HuggingFace `datasets.Image` layout),
* a string path or URL pointing at an image file,
* a `list` of any of those (several images in one row).

```python
ParquetImageDataset(
    path: Union[str, Path, List[str], List[Path]],
    image_key: Optional[Union[str, Sequence[str]]] = None,
    label_key: Optional[Union[str, List[str]]] = None,
    transforms: Optional[Compose] = None,
    return_path: bool = False,
    path_key: Optional[str] = None,
    classes: Optional[Sequence[Any]] = None,
    index_mode: bool = True,
    mode: Optional[str] = None,
    loader: Optional[Callable] = None,
    cache_size: int = 2,
    columns: Optional[Sequence[str]] = None,
    num_threads: int = 4,
    cache_metadata: bool = False,
    multi_image: str = 'auto',
    max_images: Optional[int] = None
)
```

* `path` — a `.parquet` file, a directory of `*.parquet` shards, a glob pattern
  (`'shards/**/*.parquet'`), or a list of those. Rows are addressed globally
  across every shard, and overlapping inputs are deduplicated in first-seen order.
* `image_key` — one column or several, or `None` to auto-detect; pass
  `detect_image_keys()`-style detection results or read `dataset.image_keys`.
  Detection looks at the schema (`binary`/`struct`/`string`/`list` columns only),
  samples values, and decodes them, so a `caption` text column or a `thumbnail_hash`
  binary column is not mistaken for image data.
* `label_key` — one column, or several for a label vector. `None` returns `None`.
* `classes` — explicit class list; matching labels are mapped to indices. Without
  it, string labels need `index_mode=False` to be sorted into a class list, while
  integer labels stay dense as-is (`index_mode=True`) or are remapped (`False`).
* `cache_size` — row groups kept in the LRU cache; `0` disables caching.
* `cache_metadata` — persist the shard index and class mapping next to the data
  (see `refresh_metadata_cache()`), skipping the scan on re-initialization.
* `mode` — optional PIL conversion, e.g. `'RGB'`; `None` keeps the decoded mode.
* `multi_image` — how a row with several images is combined: `'auto'` stacks when
  the transforms already return equally shaped tensors (else a list), `'stack'`
  always stacks, `'list'` always returns a list. Single-image rows are unaffected.
* `max_images` — cap the number of images taken from one row.

#### Example Usage

```python
from codon.data import ParquetImageDataset

dataset = ParquetImageDataset(
    path='data/images',            # a directory of *.parquet shards
    label_key='label',             # image_key detected automatically
    transforms=Compose([Resize((224, 224)), ToTensor()]),
    cache_size=4,
)

print(dataset.image_keys)         # ['image'] - detected, not guessed by you
item = dataset[0]
print(item.image.shape, item.label, item.row, item.key)

print(dataset.summary())          # shards, rows, row groups, image_key, ...
print(dataset.classes)            # ['cat', 'dog'] (or None for free-form labels)
print(dataset.get_row(0))         # raw columns, image left undecoded
print(dataset.get_statistics())   # {'mean': [...], 'std': [...]}
```

Rows carrying several images:

```python
# A list column, e.g. video frames or augmented views.
clip = ParquetImageDataset(
    path='data/clips',
    image_key='frames',
    transforms=Compose([Resize((224, 224)), ToTensor()]),
)
clip[0].image.shape               # torch.Size([N, 3, 224, 224])

# Two separate image columns, stacked in column order.
pair = ParquetImageDataset(path='data/pairs', image_key=['left', 'right'])
pair[0].image.shape               # torch.Size([2, 3, H, W])

# Keep them separate, or bound the count per row.
ParquetImageDataset(path='data/clips', image_key='frames', multi_image='list')
ParquetImageDataset(path='data/clips', image_key='frames', max_images=8)
```

Inspect detection without relying on it:

```python
probe = ParquetImageDataset(path='data/images', label_key='label')
probe.detect_image_keys()                          # ranked candidates
probe.detect_image_keys(['image', 'caption'])      # score specific columns
probe.detect_image_keys(strict=False)              # [] instead of raising
```

Helpers for training:

```python
# Warm the row-group cache in parallel before the first epoch.
dataset.prefetch()

# One rank's rows, no overlap and no extra memory.
shard = dataset.split(rank=0, world_size=8)

# Batching needs dicts, because default_collate does not accept the dataclass.
loader = dataset.compose(collate_fn=dataset.collate_dict()).loader(
    batch_size=32, shuffle=True, num_workers=8,
)
for batch in loader:
    images = batch['image']       # [32, 3, 224, 224]
    labels = batch['label']       # [32]
```

`state_dict()` / `load_state_dict()` persist the shard list, the class mapping,
the image columns, and the row addressing, and the dataset is picklable, so
DataLoader workers reopen their own parquet handles after spawn. `close()` (or a
`with` block) releases them explicitly.

---

## Chunked Token Stream

### ChunkedTokenStream

Stream packed token chunks for language model training.

#### Constructor

```python
ChunkedTokenStream(
    data: Union[Iterable, CodonDataset],
    chunk_len: int,
    batch_size: int,
    seq_len: int,
    eos_token_id: int
)
```

**Constraint:** `chunk_len = batch_size * (seq_len + 1)`

#### Example Usage

```python
from codon.data import ChunkedTokenStream, FlatDataset

source = FlatDataset('tokens.jsonl', exclude={'source': 'books'})
stream = ChunkedTokenStream(
    data=source,
    chunk_len=8192,
    batch_size=8,
    seq_len=1023,
    eos_token_id=0
)

for inputs, labels in stream:
    print(f"Inputs: {inputs.shape}")   # [8, 1023]
    print(f"Labels: {labels.shape}")   # [8, 1023]
```

---

## Stateful Protocol

Datasets can implement state_dict/load_state_dict for checkpointing:

```python
class MyStatefulDataset(CodonDataset):
    def state_dict(self) -> Dict[str, Any]:
        return {'offset': self._offset}
    
    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._offset = state['offset']
```

---

## Notes

1. **Lazy Loading**: FlatDataset supports lazy loading for large files.
2. **Parquet Optimization**: Reads only needed columns/row groups.
3. **Image Caching**: Can cache metadata to speed up initialization.
4. **TAR Benefits**: Reduces I/O overhead for many small files.
