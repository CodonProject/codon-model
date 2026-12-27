import random

import torch

from research.train_speaker import batch, crop_pair, pair_loss, shard_files


def test_disjoint_crops_and_rejections():
    wave = torch.arange(50000).float().view(1, -1)
    for seed in range(8):
        ref, target = crop_pair(wave, random.Random(seed))
        assert ref.shape == (1, 32000) and target.shape == (1, 16000)
        assert max(ref.min() - target.max(), target.min() - ref.max()) >= 1600
    assert crop_pair(wave[:, :49000], random.Random(0)) is None
    assert crop_pair(torch.zeros_like(wave), random.Random(0)) is None


def test_pairs_have_lower_loss_than_shuffled():
    x = torch.eye(6, requires_grad=True)
    assert pair_loss(x, x) < pair_loss(x, x.roll(1, 0))
    pair_loss(x, x).backward()
    assert torch.isfinite(x.grad).all()


def test_completed_cache_and_batch(tmp_path, monkeypatch):
    root = tmp_path / ".codon_cache/archives/WenetSpeech4TTS_Premium_2.tar.gz-hash"
    wavs = root / "WenetSpeech4TTS_Premium_2/wavs"
    wavs.mkdir(parents=True)
    (root / ".complete").touch()
    for i in range(4):
        (wavs / f"{i}.wav").touch()
    paths = shard_files(tmp_path, 2)
    assert len(paths) == 4
    monkeypatch.setattr("research.train_speaker.load_audio",
                        lambda path, sample_rate: torch.ones(1, 50000) * (1 + int(path.stem)))
    a, b = batch(paths, 4, random.Random(42), "cpu")
    assert len(a.unique()) == 4
    assert torch.equal(a[:, :, 0], b[:, :, 0])

