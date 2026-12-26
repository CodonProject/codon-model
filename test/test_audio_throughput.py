'''Tests for the audio data-loading throughput optimizations.'''
import math
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

import codon.data.audio as audio_module
from codon.data.audio import (
    AudioDataset,
    AudioToWaveform,
    TarAudioDataset,
    TarAudioIterableDataset,
    WaveformToMel,
    _decode_limit_from_transforms,
    load_audio,
)
from codon.data.archive import ManifestMatcher
from codon.pipeline.common import TaskPipelineBase


def _write_wav(path: Path, num_frames: int = 16000, sample_rate: int = 16000) -> None:
    values = (np.sin(np.arange(num_frames, dtype=np.float32) * 0.01) * 12000).astype('<i2')
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(values.tobytes())


class _IndexDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        return torch.tensor(index)


class _StreamDataset(IterableDataset):
    def __iter__(self):
        yield torch.tensor(0)


class _DummyPipeline(TaskPipelineBase):
    def __init__(self, config):
        super().__init__(config, callbacks=[])

    def train_step(self, batch):
        return {}

    def _build_optimizers(self):
        return {}, {}


class AudioThroughputTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix='codon_audio_perf_')
        self.root = Path(self._temp.name)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_load_audio_num_samples_matches_full_then_crop(self) -> None:
        path = self.root / 'long.wav'
        _write_wav(path, num_frames=16000)
        full = load_audio(path, sample_rate=16000, mono=True)
        limited = load_audio(path, sample_rate=16000, mono=True, num_samples=3200)
        self.assertEqual(tuple(limited.shape), (1, 3200))
        self.assertTrue(torch.equal(limited, full[..., :3200]))

        resampled = load_audio(path, sample_rate=8000, mono=True)
        resampled_limited = load_audio(path, sample_rate=8000, mono=True, num_samples=1600)
        self.assertEqual(tuple(resampled_limited.shape), (1, 1600))
        self.assertTrue(torch.equal(resampled_limited, resampled[..., :1600]))

        empty = load_audio(path, sample_rate=16000, num_samples=0)
        self.assertEqual(tuple(empty.shape), (1, 0))
        with self.assertRaises(ValueError):
            load_audio(path, sample_rate=16000, num_samples=-1)

    def test_waveform_to_mel_matches_torchaudio(self) -> None:
        try:
            import torchaudio
        except ImportError:  # pragma: no cover
            self.skipTest('torchaudio is not installed')
        waveform = torch.randn(1, 8000)
        to_mel = WaveformToMel(num_mel_bins=80, sample_rate=16000, max_frames=100)
        got = to_mel(waveform)
        reference = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=400, hop_length=160, win_length=400,
            n_mels=80, power=2.0, mel_scale='slaney', norm='slaney',
        )(waveform)
        reference = torch.log10(reference.clamp(min=1e-10))[:, :100]
        frames = reference.shape[-1]
        self.assertTrue(got.shape[-1] >= frames)
        self.assertTrue(torch.allclose(got[:, :frames], reference, atol=1e-4, rtol=0))
        self.assertTrue(torch.all(got[:, frames:] == -10.0))

    def test_decode_limit_detection_and_dataset_wiring(self) -> None:
        waveform = AudioToWaveform(sample_rate=16000, duration=0.05)
        self.assertEqual(_decode_limit_from_transforms(waveform), 800)
        self.assertEqual(_decode_limit_from_transforms([waveform]), 800)
        self.assertIsNone(
            _decode_limit_from_transforms(
                AudioToWaveform(sample_rate=16000, duration=0.05, random_crop=True)
            )
        )
        self.assertIsNone(_decode_limit_from_transforms(lambda x: x))

        path = self.root / 'class_a' / 'a.wav'
        path.parent.mkdir(parents=True)
        _write_wav(path, num_frames=4000)
        calls = []
        original = audio_module.load_audio

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return original(*args, **kwargs)

        with mock.patch.object(audio_module, 'load_audio', spy):
            dataset = AudioDataset(
                self.root, sample_rate=16000,
                transforms=[AudioToWaveform(sample_rate=16000, duration=0.05)],
            )
            self.assertEqual(dataset._decode_samples, 800)
            item = dataset[0]
            self.assertEqual(tuple(item.audio.shape), (1, 800))
            self.assertEqual(calls[-1].get('num_samples'), 800)
            shard = dataset.split(rank=0, world_size=2)
            self.assertEqual(shard._decode_samples, 800)

    def test_tar_datasets_compute_decode_hint_and_match_once(self) -> None:
        import io
        import tarfile

        payload_path = self.root / 'a.wav'
        _write_wav(payload_path, num_frames=4000)
        payload = payload_path.read_bytes()
        archive = self.root / 'audio.tar.gz'
        with tarfile.open(archive, 'w:gz') as handle:
            for name in ('ds/cat/a.wav', 'ds/dog/b.wav'):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                handle.addfile(info, io.BytesIO(payload))

        transform = AudioToWaveform(sample_rate=16000, duration=0.05)
        dataset = TarAudioDataset(archive, transforms=transform, sample_rate=16000)
        self.assertEqual(dataset._decode_samples, 800)
        self.assertEqual(tuple(dataset[0].audio.shape), (1, 800))

        manifest = self.root / 'labels.csv'
        manifest.write_text('audio,label\nds/cat/a.wav,cat\nds/dog/b.wav,dog\n', encoding='utf-8')
        stream = TarAudioIterableDataset(
            archive, manifest_path=manifest, transforms=transform, sample_rate=16000,
        )
        self.assertEqual(stream._decode_samples, 800)

        class CountingMatcher:
            def __init__(self, inner):
                self.inner = inner
                self.calls = []

            def match(self, member):
                self.calls.append(member)
                return self.inner.match(member)

        counter = CountingMatcher(stream._matcher)
        stream._matcher = counter
        items = list(stream)
        self.assertEqual([item.label for item in items], [0, 1])
        self.assertEqual(len(counter.calls), 2)

    def test_pipeline_loader_persistent_workers_and_reuse(self) -> None:
        config = SimpleNamespace(
            device='cpu', seed=None, use_progress=False, save_every_steps=0,
            learning_rate=0.0, max_steps=None, batch_size=2, num_workers=2,
            persistent_workers=True, prefetch_factor=3, use_ema=False, compiled=False,
        )
        pipeline = _DummyPipeline(config)
        dataset = _IndexDataset()
        loader = pipeline._make_loader(dataset, shuffle=True)
        self.assertIsInstance(loader, DataLoader)
        self.assertTrue(loader.persistent_workers)
        self.assertEqual(loader.prefetch_factor, 3)
        epochs = pipeline.iterate_epochs(dataset)
        self.assertIs(next(epochs), next(epochs))

        stream_loader = pipeline._make_loader(_StreamDataset(), shuffle=True)
        self.assertIsInstance(stream_loader, DataLoader)
        self.assertEqual(stream_loader.prefetch_factor, 3)

        config.persistent_workers = False
        disabled = pipeline._make_loader(dataset, shuffle=True)
        self.assertFalse(disabled.persistent_workers)

        config.num_workers = 0
        single = pipeline._make_loader(dataset, shuffle=True)
        self.assertFalse(single.persistent_workers)
        self.assertIsNone(single.prefetch_factor)


if __name__ == '__main__':
    unittest.main(verbosity=2)
