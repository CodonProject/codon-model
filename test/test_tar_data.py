import io
import os
import struct
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

from codon.data import (
    AudioDataset,
    ImageDataset,
    TarAudioDataset,
    TarAudioIterableDataset,
    TarImageDataset,
)
from codon.data.archive import (
    ManifestMatcher,
    close_tar_readers,
    extract_archive,
    list_tar_members,
    read_manifest_entries,
    resolve_archive_paths,
)
from codon.data.audio import (
    AudioToWaveform,
    WaveformToMel,
    collate_audio_items,
)
from codon.data.image import collate_image_items


def _image_bytes(color=(120, 60, 30), size=(16, 12)):
    array = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    array[..., 0] = color[0]
    array[..., 1] = color[1]
    array[..., 2] = color[2]
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return buffer.getvalue()


def _wav_bytes(num_frames=1600, sample_rate=16000, value=1200):
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(struct.pack('<' + 'h' * num_frames, *([value] * num_frames)))
    return buffer.getvalue()


def _add_member(handle: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    handle.addfile(info, io.BytesIO(payload))


class TarDataTest(unittest.TestCase):

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix='codon_tar_test_')
        self.root = Path(self._temp.name)
        self.image_payload = _image_bytes()
        self.wav_payload = _wav_bytes()

    def tearDown(self) -> None:
        close_tar_readers()
        self._temp.cleanup()

    def _write_image_archive(self, name: str, mode: str = 'w:gz', prefix: str = 'ds'):
        path = self.root / name
        with tarfile.open(path, mode) as handle:
            _add_member(handle, f'{prefix}/cat/a.png', self.image_payload)
            _add_member(handle, f'{prefix}/cat/b.png', self.image_payload)
            _add_member(handle, f'{prefix}/dog/c.png', self.image_payload)
            _add_member(handle, f'{prefix}/readme.txt', b'not an image')
        return path

    def _write_audio_archive(self, name: str, mode: str = 'w:gz', prefix: str = 'ds'):
        path = self.root / name
        with tarfile.open(path, mode) as handle:
            _add_member(handle, f'{prefix}/cat/a.wav', self.wav_payload)
            _add_member(handle, f'{prefix}/dog/b.wav', self.wav_payload)
            _add_member(handle, f'{prefix}/notes.txt', b'not audio')
        return path

    def test_archive_helpers_and_extract_cache(self) -> None:
        archive = self._write_image_archive('imgs.tar.gz')
        self.assertEqual(resolve_archive_paths(archive), [archive.resolve()])
        self.assertIsNone(resolve_archive_paths(self.root / 'missing-directory'))
        self.assertEqual(len(list_tar_members(archive, ('.png',))), 3)
        extracted = extract_archive(archive, extensions=('.png',))
        self.assertEqual(len(list(extracted.rglob('*.png'))), 3)
        self.assertTrue((extracted / '.complete').is_file())
        first = extracted.stat().st_mtime_ns
        self.assertEqual(extract_archive(archive, extensions=('.png',)), extracted)
        self.assertEqual(extracted.stat().st_mtime_ns, first)

    def test_tar_image_dataset_labels_manifest_and_loader(self) -> None:
        archive = self._write_image_archive('imgs.tar.gz')
        dataset = TarImageDataset(archive, transforms=ToTensor(), return_path=True)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset.classes, ['cat', 'dog'])
        self.assertEqual(dataset.labels, [0, 0, 1])
        item = dataset[0]
        self.assertEqual(tuple(item.image.shape), (3, 12, 16))
        self.assertEqual(item.label, 0)
        self.assertEqual(item.path.as_posix(), 'ds/cat/a.png')
        self.assertEqual(dataset.with_path(1).path.as_posix(), 'ds/cat/b.png')
        self.assertEqual(dataset.summary()['samples'], 3)
        batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_image_items)))
        self.assertEqual(tuple(batch.image.shape), (2, 3, 12, 16))
        self.assertTrue(torch.equal(batch.label, torch.tensor([0, 0])))

        manifest = self.root / 'images.csv'
        manifest.write_text(
            'image,label\n'
            '../ds/cat/a.png,cat\n'
            '../ds/dog/c.png,dog\n'
            '../ds/missing.png,cat\n',
            encoding='utf-8',
        )
        manifest_dataset = TarImageDataset(
            archive, transforms=ToTensor(), manifest_path=manifest,
            return_path=True, skip_missing=True,
        )
        self.assertEqual(len(manifest_dataset), 2)
        self.assertEqual(manifest_dataset.classes, ['cat', 'dog'])
        self.assertEqual(manifest_dataset.labels, [0, 1])
        with self.assertRaises(FileNotFoundError):
            TarImageDataset(archive, manifest_path=manifest, skip_missing=False)

    def test_tar_image_direct_and_image_dataset_dispatch(self) -> None:
        plain = self._write_image_archive('imgs.tar', mode='w')
        direct = TarImageDataset(plain, mode='direct', transforms=ToTensor())
        self.assertEqual(len(direct), 3)
        self.assertEqual(tuple(direct[0].image.shape), (3, 12, 16))
        auto = ImageDataset(plain, transforms=ToTensor())
        self.assertIsInstance(auto, TarImageDataset)
        self.assertEqual(auto.classes, ['cat', 'dog'])
        with self.assertRaises(ValueError):
            TarImageDataset(
                plain,
                mode='direct',
                loader=lambda p: Image.open(p),
            )
        extracted = TarImageDataset(
            self._write_image_archive('custom.tar.gz'),
            mode='extract',
            loader=lambda path: Image.open(path).convert('RGB').resize((8, 8)),
        )
        self.assertEqual(tuple(extracted[0].image.size), (8, 8))

    def test_tar_image_verify_and_split(self) -> None:
        archive = self._write_image_archive('imgs.tar.gz')
        dataset = TarImageDataset(archive, transforms=ToTensor(), verify=True)
        self.assertEqual(dataset.split(0, 2).labels + dataset.split(1, 2).labels, dataset.labels)
        self.assertEqual(dataset.split(0, 2).__len__(), 1)
        self.assertEqual(dataset.split(1, 2).__len__(), 2)
        dataset.close()

    def test_tar_audio_dataset_direct_extract_and_manifest(self) -> None:
        archive = self._write_audio_archive('audios.tar.gz')
        transform = AudioToWaveform(sample_rate=16000, duration=0.1)
        dataset = TarAudioDataset(
            archive, sample_rate=16000, transforms=transform, return_path=True,
        )
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.classes, ['cat', 'dog'])
        self.assertEqual(dataset.labels, [0, 1])
        item = dataset[0]
        self.assertEqual(tuple(item.audio.shape), (1, 1600))
        self.assertEqual(item.path, 'ds/cat/a.wav')
        batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_audio_items)))
        self.assertEqual(tuple(batch.audio.shape), (2, 1, 1600))
        self.assertTrue(torch.equal(batch.label, torch.tensor([0, 1])))

        mel_transform = [
            transform,
            WaveformToMel(num_mel_bins=8, max_frames=20, sample_rate=16000),
        ]
        auto = AudioDataset(archive, sample_rate=16000, transforms=mel_transform)
        self.assertIsInstance(auto, TarAudioDataset)
        self.assertEqual(tuple(auto[0].audio.shape), (8, 20))

        plain = self._write_audio_archive('audios.tar', mode='w')
        direct = TarAudioDataset(plain, mode='direct', sample_rate=16000, transforms=transform)
        self.assertEqual(tuple(direct[0].audio.shape), (1, 1600))

        manifest = self.root / 'items.lst'
        manifest.write_text(
            'utt0 ../x/a/a.wav ../t/0.txt\n'
            'utt1 ../x/a/b.wav ../t/1.txt\n'
            'utt2 ../x/a/missing.wav ../t/2.txt\n',
            encoding='utf-8',
        )
        listed = TarAudioDataset(
            archive, manifest_path=manifest, sample_rate=16000,
            transforms=transform, skip_missing=True,
        )
        self.assertEqual(len(listed), 2)
        self.assertEqual([record[1] for record in listed.records], ['ds/cat/a.wav', 'ds/dog/b.wav'])
        with self.assertRaises(FileNotFoundError):
            TarAudioDataset(archive, manifest_path=manifest, skip_missing=False)

    def test_tar_audio_manifest_labels(self) -> None:
        archive = self._write_audio_archive('audios.tar.gz')
        manifest = self.root / 'labels.csv'
        manifest.write_text(
            'audio,label\n'
            'ds/cat/a.wav,speech\n'
            'ds/dog/b.wav,music\n',
            encoding='utf-8',
        )
        dataset = TarAudioDataset(archive, manifest_path=manifest, classes=['music', 'speech'])
        self.assertEqual(dataset.classes, ['music', 'speech'])
        self.assertEqual(dataset.labels, [1, 0])
        waveform = AudioToWaveform(sample_rate=16000, duration=0.1)
        stream = TarAudioIterableDataset(
            archive, manifest_path=manifest, classes=['music', 'speech'],
            sample_rate=16000, transforms=waveform, return_path=True,
        )
        items = list(stream)
        self.assertEqual([item.label for item in items], [1, 0])
        self.assertEqual([item.path for item in items], ['ds/cat/a.wav', 'ds/dog/b.wav'])

    def test_tar_audio_stream_and_split(self) -> None:
        archive = self._write_audio_archive('audios.tar.gz')
        waveform = AudioToWaveform(sample_rate=16000, duration=0.1)
        stream = TarAudioIterableDataset(archive, sample_rate=16000, transforms=waveform)
        items = list(stream)
        self.assertEqual(len(items), 2)
        self.assertEqual(tuple(items[0].audio.shape), (1, 1600))
        self.assertEqual(stream.classes if stream.classes else [], [])
        shards = [
            TarAudioDataset(archive, transforms=waveform, sample_rate=16000).split(rank, 2)
            for rank in range(2)
        ]
        self.assertEqual(sum(len(shard) for shard in shards), 2)
        self.assertEqual(sorted(record[1] for shard in shards for record in shard.records), ['ds/cat/a.wav', 'ds/dog/b.wav'])

    def test_manifest_helpers(self) -> None:
        manifest = self.root / 'rows.csv'
        manifest.write_text('path,label\na.wav,cat\n', encoding='utf-8')
        self.assertEqual(read_manifest_entries(manifest), [('a.wav', 'cat')])
        headerless = self.root / 'rows.tsv'
        headerless.write_text('a.wav\t0\nb.wav\t1\n', encoding='utf-8')
        self.assertEqual(read_manifest_entries(headerless), [('a.wav', '0'), ('b.wav', '1')])
        matcher = ManifestMatcher([('x/y/a.wav', 'cat')])
        self.assertEqual(matcher.match('ds/y/a.wav'), 'cat')
        self.assertIs(matcher.match('ds/y/other.wav'), ManifestMatcher.MISSING)

    def test_unsafe_members_are_skipped(self) -> None:
        archive = self.root / 'unsafe.tar'
        with tarfile.open(archive, 'w') as handle:
            _add_member(handle, '../escape.png', self.image_payload)
            _add_member(handle, 'safe.png', self.image_payload)
        names = [name for name, _ in list_tar_members(archive)]
        self.assertEqual(names, ['safe.png'])
        dataset = TarImageDataset(archive, transforms=ToTensor())
        self.assertEqual(len(dataset), 1)
        self.assertFalse((self.root.parent / 'escape.png').exists())
        extracted = extract_archive(archive)
        self.assertEqual([p.name for p in extracted.rglob('*.png')], ['safe.png'])

    def test_empty_or_invalid_archive(self) -> None:
        empty = self.root / 'empty.tar.gz'
        with tarfile.open(empty, 'w:gz') as handle:
            _add_member(handle, 'readme.txt', b'no images')
        with self.assertRaises(FileNotFoundError):
            TarImageDataset(empty)
        with self.assertRaises((FileNotFoundError, ValueError)):
            ImageDataset(self.root / 'not-archive-file')
        not_exists = self.root / 'missing.tar.gz'
        with self.assertRaises(FileNotFoundError):
            TarImageDataset(not_exists)


if __name__ == '__main__':
    unittest.main()
