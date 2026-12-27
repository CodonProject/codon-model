import io
import itertools

import pytest
import torch
from PIL import Image

from research.finetune_audio import objective


def test_relative_audio_objective():
    target = torch.randn(2, 1, 1600) * 0.08
    target[0].zero_()
    y = (target + torch.randn_like(target) * 0.01).requires_grad_()
    loss = objective(y, target)
    assert loss > objective(target, target)
    loss.backward()
    assert y.grad.isfinite().all()


def test_image_stream_resumes_without_reordering(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from research.train_image import ImageSplit

    data = tmp_path / "data"
    data.mkdir()
    records = []
    for i in range(19):
        buf = io.BytesIO()
        Image.new("L", (21, 31), i * 10).save(buf, "PNG")
        records.append({"bytes": buf.getvalue(), "path": None})
    pq.write_table(pa.table({"image": records}), data / "train-0.parquet", row_group_size=2)
    dataset = ImageSplit(tmp_path, "train", 16)
    assert dataset.fixed(4).shape == (4, 3, 16, 16)
    whole = list(itertools.islice(dataset.stream(123), 41))
    for offset in (5, 16, 19, 35):
        resumed = dataset.stream(123, offset)
        for expected in whole[offset:]:
            torch.testing.assert_close(next(resumed), expected)


def test_image_training_objective():
    pytest.importorskip("pyarrow")
    from research.train_image import image_loss
    from research.image_vae import TinyImageVAE

    model = TinyImageVAE(channels=(32, 32, 48, 64, 64), depth=1)
    x = torch.rand(2, 3, 32, 48) * 2 - 1
    y, p = model(x)
    loss, pixel, kl = image_loss(y, x, p, 1e-4)
    assert loss >= pixel and kl >= 0
    loss.backward()
    assert all(param.grad.isfinite().all() for param in model.parameters())



def test_tiny_image_pipeline_resume(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from codon.pipeline.base import PipelinePhase
    from research import train_image as trainer

    data = tmp_path / "data"
    data.mkdir()
    rows = []
    for color in range(8):
        buf = io.BytesIO()
        Image.new("RGB", (40, 32), (color * 24, 43, 97)).save(buf, "PNG")
        rows.append({"bytes": buf.getvalue(), "path": None})
    for split in ("train", "validation"):
        pq.write_table(pa.table({"image": rows}), data / f"{split}-0.parquet", row_group_size=2)
    adapter = trainer.PipelineImageVAE
    monkeypatch.setattr(trainer, "PipelineImageVAE",
                        lambda: adapter(channels=(32, 32, 48, 64, 64), depth=1))
    args = ["--data", str(tmp_path), "--size", "32", "--device", "cpu",
            "--steps", "3", "--warmup", "1", "--eval-size", "2", "--ema",
            "--grad-accum", "2", "--eval-every", "1", "--no-progress"]
    split_args = args + ["--output", str(tmp_path / "split")]
    trainer.main(split_args + ["--stop-at", "1"])
    checkpoint = tmp_path / "split" / "last.pt"
    trainer.main(split_args + ["--resume", str(checkpoint)])
    trainer.main(args + ["--output", str(tmp_path / "whole")])
    with torch.serialization.safe_globals([PipelinePhase]):
        resumed = torch.load(checkpoint, weights_only=True)
        whole = torch.load(tmp_path / "whole/last.pt", weights_only=True)
    assert resumed["__pipeline__"] == "TinyImagePipeline"
    assert resumed["state"]["global_step"] == 3
    assert resumed["payload"]["consumed"] == 6
    assert (tmp_path / "split/step_0000003.png").exists()
    for field in ("model", "ema"):
        torch.testing.assert_close(resumed["payload"][field], whole["payload"][field], rtol=0, atol=0)
