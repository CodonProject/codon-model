import pytest
import torch
from codon.block.norm import LayerNorm
from codon.ops import audio
from codon.ops.audio._dispatch import triton, eligible

gpu = pytest.mark.skipif(
    triton is None or not torch.cuda.is_available() or not torch.version.cuda
    or torch.cuda.get_device_capability()[0] < 8, reason="requires Ampere+ CUDA and Triton")


def test_dispatch():
    assert not eligible(torch.ones(1), "norm")
    with pytest.raises(ValueError), audio.audio_kernels("unknown"):
        pass


def compare(y, ref, inputs):
    g = torch.randn_like(y)
    actual = torch.autograd.grad(y, inputs, g)
    expected = torch.autograd.grad(ref, inputs, g)
    tol = 0.02 if y.dtype == torch.bfloat16 else 2e-5
    for a, b in zip((y, *actual), (ref, *expected)):
        assert (a.float()-b.float()).norm() <= tol * b.float().norm() + 1e-6


@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_training(dtype, monkeypatch):
    monkeypatch.delenv("CODON_DISABLE_AUDIO_TRITON", raising=False)
    x = torch.randn(2, 37, 19, device="cuda", dtype=dtype, requires_grad=True)
    r = torch.randn_like(x, requires_grad=True)
    norm = LayerNorm(37, channel_first=True).cuda()
    with audio.audio_kernels():
        assert audio.try_channel_norm(x, norm) is None
        torch.manual_seed(77)
        ref = audio.project_sphere(x, .05)
    torch.manual_seed(77)
    compare(audio.project_sphere(x, .05), ref, (x,))
    a = norm(x)
    compare(audio.try_channel_norm(x, norm, r, .5), r + .5 * (a * a.sigmoid()),
            (x, r, norm.weight, norm.bias))
    history = r.detach()[..., -7:]
    for scale in (2, 4, 8):
        compare(audio.try_pack(x, history, 7, scale),
                torch.cat((history, x.repeat_interleave(scale, -1)), -1), (x,))


@gpu
def test_optional(monkeypatch):
    monkeypatch.delenv("CODON_DISABLE_AUDIO_TRITON", raising=False)
    x = torch.randn(1, 17, 39, device="cuda", requires_grad=True)
    u = torch.randn_like(x, requires_grad=True)
    norm = LayerNorm(39, channel_first=False).cuda()
    with audio.audio_kernels("residual", "conv", "attention"):
        r, y = audio.add_layernorm(x, u, norm, .5)
        ref = x + .5 * u
        compare(r+y, ref+norm(ref), (x, u, norm.weight, norm.bias))
        with torch.no_grad():
            conv = torch.nn.Conv1d(17, 31, 3).cuda()
            expected = conv.cpu()(x.cpu()).cuda()
            torch.testing.assert_close(audio.try_short_conv(x, conv.cuda()), expected,
                                       atol=1e-5, rtol=1e-5)
            k, v = torch.randn(2, 1, 3, 70, 64, device="cuda")
            pos = torch.arange(70, device="cuda")
            for n in (1, 2, 4):
                q = torch.randn_like(k[:, :, -n:])
                delta = pos[-n:, None] - pos
                mask = (delta >= 0) & (delta <= 31)
                scores = (q.double() @ k.double().transpose(-1, -2)) / 8
                ref = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v.double()
                torch.testing.assert_close(audio.try_short_attention(q, k, v, 31), ref.float())

