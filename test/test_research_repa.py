import torch
from research.repa import parse_record, semantic_losses


def test_wenet_pair_validation():
    row = "id\t测试。\n\t[[10, 80], [80, 150]]"
    assert parse_record("id", row)[0] == "测试"
    assert parse_record("other", row) is None
    assert parse_record("id", row.replace("测试", "测试三")) is None
    assert parse_record("id", row.replace("测试", "测试3")) is None


def test_repa_skips_unmatched_crops():
    model = torch.nn.Module()
    model.repa_head = torch.nn.Linear(3, 4)
    latent = torch.randn(2, 3, 5, requires_grad=True)
    class Teacher:
        center = torch.zeros(1, 4)
        bank = {"other": torch.eye(4)[:1]}

        def __call__(self, text):
            return torch.ones(1, 4)

    teacher = Teacher()
    cosine, contrast = semantic_losses(model, teacher, latent, ["test", ""])
    assert list(teacher.bank) == ["test"]
    assert contrast.item() > 0
    loss = cosine + contrast
    loss.backward()
    assert latent.grad[0].abs().sum() > 0
    assert latent.grad[1].abs().sum() == 0
    assert model.repa_head.weight.grad is not None
