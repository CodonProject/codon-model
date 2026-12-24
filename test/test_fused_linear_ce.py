'''Fused linear cross-entropy: loss math, model hooks and pipeline wiring.

Covers:
- ``fused_linear_cross_entropy`` matches F.linear + F.cross_entropy for 2-D/3-D
  inputs, bias, ignore_index, sum/mean and shift;
- MotifA1 / MotifA2 return the pre-projection hidden states with
  ``return_last_hidden=True`` and fused-path gradients match the logits path;
- ``resolve_fused_linear_ce`` / auto detection and explicit-enable errors;
- PretrainPipeline ``_fwd_loss_bwd`` + ``evaluate`` and SFTPipeline
  ``_fwd_loss_bwd`` give matching loss/gradients with <-> without fused CE;
- MotifChord forward exposes the ``return_last_hidden`` contract.
'''
import contextlib
import copy
import inspect
import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import torch.nn as nn

from codon.loss.cross_entropy import (
    chunked_cross_entropy, fused_linear_cross_entropy,
)
from codon.motif.motif_a1 import MotifA1
from codon.motif.motif_a2 import MotifA2
from codon.motif.chord.model import MotifChord
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput
from codon.pipeline.base import (
    resolve_fused_linear_ce, supports_fused_linear_ce,
)
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline
from codon.pipeline.sft import SFTConfig, SFTPipeline, SFTStage
from codon.utils.lifecycle import ExitManager

VOCAB = 64


class _FakeTokenizer:
    class _Fast:
        eos_token_id = 0

    fast_tokenizer = _Fast()


def _tiny_model(kind='a1'):
    cls = MotifA1 if kind == 'a1' else MotifA2
    return cls(
        vocab_size=VOCAB, model_dim=16, num_layers=1, num_heads=2,
        num_kv_heads=1, dropout=0.0,
    )


def _setup(pipe):
    with mock.patch.object(ExitManager, 'register', lambda self, fn=None, *a, **k: fn):
        pipe.setup()


def _grads(model):
    return {n: p.grad.detach().clone()
            for n, p in model.named_parameters() if p.grad is not None}


# ---------------------------------------------------------------------------
# loss math
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', [(5, 16), (2, 4, 16)])
@pytest.mark.parametrize('shift', [False, True])
@pytest.mark.parametrize('with_bias', [False, True])
@pytest.mark.parametrize('reduction', ['mean', 'sum'])
@pytest.mark.parametrize('chunk', [1, 3, 1024])
def test_fused_loss_matches_reference(shape, shift, with_bias, reduction, chunk):
    torch.manual_seed(0)
    vocab = shape[-1]
    hidden = torch.randn(*shape[:-1], 8, requires_grad=True)
    weight = torch.randn(vocab, 8, requires_grad=True)
    bias = torch.randn(vocab, requires_grad=True) if with_bias else None
    labels = torch.randint(0, vocab, shape[:-1])
    if shift:
        if labels.dim() == 1:
            labels[1] = -100
        else:
            labels[:, 1] = -100
    else:
        labels.view(-1)[::3] = -100

    got = fused_linear_cross_entropy(
        hidden, weight, labels, bias, chunk_size=chunk,
        shift=shift, reduction=reduction)
    logits = F.linear(hidden, weight, bias)
    if shift:
        if logits.dim() == 2:
            logits, labels_ref = logits[:-1], labels[1:]
        else:
            logits, labels_ref = logits[:, :-1], labels[:, 1:]
    else:
        labels_ref = labels
    want = F.cross_entropy(
        logits.reshape(-1, vocab), labels_ref.reshape(-1),
        ignore_index=-100, reduction=reduction)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    # gradients flow to hidden / weight / bias
    for t in (hidden, weight) + ((bias,) if bias is not None else ()):
        t.grad = None
    got.backward()
    grads_fused = [t.grad.detach().clone() for t in (hidden, weight) + ((bias,) if bias is not None else ())]
    for t in (hidden, weight) + ((bias,) if bias is not None else ()):
        t.grad = None
    want.backward()
    grads_ref = [t.grad.detach().clone() for t in (hidden, weight) + ((bias,) if bias is not None else ())]
    for a, b in zip(grads_fused, grads_ref):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_chunked_and_fused_loss_agree_on_sft_shift():
    torch.manual_seed(1)
    hidden = torch.randn(2, 7, 8)
    weight = torch.randn(31, 8)
    labels = torch.randint(0, 31, (2, 7))
    fused = fused_linear_cross_entropy(
        hidden, weight, labels, chunk_size=2, shift=True)
    logits = F.linear(hidden, weight)
    chunked = chunked_cross_entropy(logits, labels, chunk_size=2, shift=True)
    torch.testing.assert_close(fused, chunked, atol=1e-5, rtol=1e-5)


def test_fused_loss_mixed_dtype_without_autocast():
    torch.manual_seed(2)
    hidden = torch.randn(3, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(13, 8, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(13, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 13, (3, 4))
    got = fused_linear_cross_entropy(
        hidden, weight, labels, bias, chunk_size=5)
    ref_hidden = hidden.detach().float().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    ref_bias = bias.detach().clone().requires_grad_()
    logits = F.linear(
        ref_hidden.to(torch.bfloat16), ref_weight.to(torch.bfloat16),
        ref_bias.to(torch.bfloat16))
    want = F.cross_entropy(logits.float().reshape(-1, 13), labels.reshape(-1))
    got.backward()
    want.backward()
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        hidden.grad.float(), ref_hidden.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        weight.grad, ref_weight.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        bias.grad, ref_bias.grad, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason='Triton fused kernel requires CUDA',
)
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_fused_loss_triton_kernel_matches_reference(dtype, monkeypatch):
    import codon.loss.cross_entropy as ce

    if not ce._HAS_TRITON:
        pytest.skip('Triton is not installed')

    torch.manual_seed(0)
    n_rows, dim, vocab = 37, 32, 97
    hidden = torch.randn(
        n_rows, dim, device='cuda', dtype=dtype, requires_grad=True)
    weight = torch.randn(
        vocab, dim, device='cuda', dtype=torch.float32, requires_grad=True)
    bias = torch.randn(
        vocab, device='cuda', dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, vocab, (n_rows,), device='cuda')
    labels[::5] = -100

    calls = {'count': 0}
    original = ce._linear_ce_triton

    def wrapped(*args, **kwargs):
        calls['count'] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(ce, '_linear_ce_triton', wrapped)
    with torch.autocast('cuda', dtype=dtype):
        got = ce.fused_linear_cross_entropy(
            hidden, weight, labels, bias, chunk_size=8)
    assert calls['count'] == 1
    got.backward()

    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    ref_bias = bias.detach().clone().requires_grad_()
    ref_logits = F.linear(
        ref_hidden, ref_weight.to(dtype), ref_bias.to(dtype))
    want = F.cross_entropy(ref_logits.float(), labels)
    want.backward()

    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        hidden.grad, ref_hidden.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        weight.grad, ref_weight.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        bias.grad, ref_bias.grad, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# model hooks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('kind', ['a1', 'a2'])
def test_model_return_last_hidden_matches_projection(kind):
    torch.manual_seed(0)
    model = _tiny_model(kind)
    model.eval()
    ids = torch.randint(1, VOCAB, (2, 8))
    full = model(ids)
    hidden_out = model(ids, return_last_hidden=True)
    assert hidden_out.logits is None
    assert hidden_out.last_hidden_state is not None
    assert hidden_out.last_hidden_state.shape == (2, 8, 16)
    torch.testing.assert_close(
        model.proj_out(hidden_out.last_hidden_state), full.logits,
        atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('kind', ['a1', 'a2'])
@pytest.mark.parametrize('shift', [False, True])
def test_model_fused_gradients_match_logits_path(kind, shift):
    torch.manual_seed(0)
    base = _tiny_model(kind)
    base.eval()
    ref_model = copy.deepcopy(base)
    fused_model = copy.deepcopy(base)
    ids = torch.randint(1, VOCAB, (2, 8))
    labels = torch.randint(0, VOCAB, (2, 8))
    labels[:, -1] = -100

    logits_out = ref_model(ids)
    if shift:
        loss_ref = F.cross_entropy(
            logits_out.logits[:, :-1, :].transpose(1, 2), labels[:, 1:])
    else:
        loss_ref = F.cross_entropy(
            logits_out.logits.reshape(-1, VOCAB), labels.reshape(-1))
    loss_ref.backward()

    hidden_out = fused_model(ids, return_last_hidden=True)
    loss_fused = fused_linear_cross_entropy(
        hidden_out.last_hidden_state, fused_model.proj_out.weight,
        labels, chunk_size=3, shift=shift)
    loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_ref, atol=1e-6, rtol=1e-5)
    grads_ref = _grads(ref_model)
    grads_fused = _grads(fused_model)
    assert set(grads_ref) == set(grads_fused) and grads_ref
    for name in grads_ref:
        torch.testing.assert_close(
            grads_fused[name], grads_ref[name], atol=1e-6, rtol=1e-5,
            msg=f'{kind} shift={shift}: gradient mismatch in {name}')


def test_motif_chord_forward_accepts_return_last_hidden():
    params = inspect.signature(MotifChord.forward).parameters
    assert 'return_last_hidden' in params


# ---------------------------------------------------------------------------
# resolver
# ---------------------------------------------------------------------------

def test_resolve_fused_linear_ce_auto_and_explicit():
    model = _tiny_model()
    assert supports_fused_linear_ce(model)
    assert resolve_fused_linear_ce(None, model=model, device='cpu') is False
    assert resolve_fused_linear_ce(None, model=model, device='cuda') is True
    assert resolve_fused_linear_ce(True, model=model, device='cpu') is True
    assert resolve_fused_linear_ce(False, model=model, device='cuda') is False


def test_resolve_fused_linear_ce_rejects_unsupported_model():
    class _NoFused(CausalLanguageModel):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.proj_out = nn.Linear(8, 16, bias=False)

        def forward(self, input_ids, start_pos=0, past_key_values=None):
            return CausalLanguageModelOutput(logits=self.proj_out(self.emb(input_ids)))

    model = _NoFused()
    assert supports_fused_linear_ce(model) is False
    assert resolve_fused_linear_ce(None, model=model, device='cuda') is False
    with pytest.raises(ValueError, match='fused_linear_ce=True'):
        resolve_fused_linear_ce(True, model=model, device='cpu')


# ---------------------------------------------------------------------------
# pipeline wiring
# ---------------------------------------------------------------------------

def _pretrain_config(ckpt_dir, **overrides):
    kwargs = dict(
        compiled=False, use_progress=False, save_every_steps=0,
        sanity_every_steps=0, ckpt_dir=ckpt_dir,
        base_context=8, target_context=8, global_batch_tokens=64,
        grad_clip_norm=0.0,
    )
    kwargs.update(overrides)
    return PretrainConfig(**kwargs)


def _sft_config(ckpt_dir, **overrides):
    kwargs = dict(
        compiled=False, use_progress=False, save_every_steps=0,
        probe_every_steps=0, ckpt_dir=ckpt_dir, lora=None,
        grad_clip_norm=0.0,
    )
    kwargs.update(overrides)
    return SFTConfig(**kwargs)


def _scratch(name):
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, 'dev', f'_fused_ce_{name}_{os.urandom(5).hex()}')
    os.makedirs(path, exist_ok=True)
    return path


def test_pretrain_config_fused_linear_ce_raises_for_unsupported_model():
    class _NoFused(CausalLanguageModel):
        def __init__(self):
            super().__init__()
            self.proj_out = nn.Linear(8, 16, bias=False)

        def forward(self, input_ids, start_pos=0, past_key_values=None):
            return CausalLanguageModelOutput(logits=self.proj_out(torch.zeros(*input_ids.shape, 8)))

    with pytest.raises(ValueError, match='fused_linear_ce=True'):
        PretrainPipeline(_NoFused(), _FakeTokenizer(),
                         _pretrain_config(_scratch('unsupported'),
                                          fused_linear_ce=True))


def test_pretrain_fused_linear_ce_matches_logits_path():
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()
    ids = torch.randint(1, VOCAB, (2, 8))
    labels = ids.clone()
    labels[:, -1] = -100
    batch = (types.SimpleNamespace(seq_len=8), ids, labels)

    def run(fused):
        torch.manual_seed(0)
        m = copy.deepcopy(model)
        pipe = PretrainPipeline(
            m, _FakeTokenizer(),
            _pretrain_config(_scratch('pt'), fused_linear_ce=fused))
        with mock.patch.object(torch, 'autocast', lambda *a, **k: contextlib.nullcontext()):
            _setup(pipe)
            assert pipe._fused_linear_ce is fused
            for opt in pipe.optimizers().values():
                opt.step = lambda: None
            for sch in pipe._schedulers.values():
                sch.step = lambda: None
            metrics = pipe.train_step(batch)
        return float(metrics['loss/train']), _grads(m)

    loss_ref, grads_ref = run(False)
    loss_fused, grads_fused = run(True)
    assert loss_fused == pytest.approx(loss_ref, abs=1e-5)
    assert set(grads_ref) == set(grads_fused) and grads_ref
    for name in grads_ref:
        torch.testing.assert_close(
            grads_fused[name], grads_ref[name], atol=1e-5, rtol=1e-4,
            msg=f'pretrain fused CE gradient mismatch in {name}')


def test_pretrain_fused_linear_ce_evaluate_matches():
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()
    ids = torch.randint(1, VOCAB, (2, 8))
    labels = ids.clone()
    labels[:, -1] = -100
    dataset = [((types.SimpleNamespace(seq_len=8), ids, labels)),
               ((types.SimpleNamespace(seq_len=8), ids.flip(0), labels.flip(0)))]

    def run(fused):
        torch.manual_seed(0)
        m = copy.deepcopy(model)
        pipe = PretrainPipeline(
            m, _FakeTokenizer(),
            _pretrain_config(_scratch('ptev'), fused_linear_ce=fused))
        with mock.patch.object(torch, 'autocast', lambda *a, **k: contextlib.nullcontext()):
            _setup(pipe)
            assert pipe._fused_linear_ce is fused
            return pipe.evaluate(dataset)

    ref = run(False)
    fused = run(True)
    assert fused['loss/eval'] == pytest.approx(ref['loss/eval'], abs=1e-5)


def test_sft_fused_linear_ce_matches_logits_path():
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()
    ids = torch.randint(1, VOCAB, (2, 8))
    labels = ids.clone()
    labels[:, -1] = -100
    batch = {'input_ids': ids, 'labels': labels}

    def run(fused):
        torch.manual_seed(0)
        m = copy.deepcopy(model)
        pipe = SFTPipeline(
            m, _FakeTokenizer(),
            stages=[SFTStage(name='s0', dataset=[batch], epochs=1)],
            config=_sft_config(_scratch('sft'), fused_linear_ce=fused))
        with mock.patch.object(torch, 'autocast', lambda *a, **k: contextlib.nullcontext()):
            _setup(pipe)
            assert pipe._fused_linear_ce is fused
            for opt in pipe.optimizers().values():
                opt.step = lambda: None
            for sch in pipe._schedulers.values():
                sch.step = lambda: None
            metrics = pipe.train_step(batch)
        return float(metrics['loss/train']), _grads(m)

    loss_ref, grads_ref = run(False)
    loss_fused, grads_fused = run(True)
    assert loss_fused == pytest.approx(loss_ref, abs=1e-5)
    assert set(grads_ref) == set(grads_fused) and grads_ref
    for name in grads_ref:
        torch.testing.assert_close(
            grads_fused[name], grads_ref[name], atol=1e-5, rtol=1e-4,
            msg=f'SFT fused CE gradient mismatch in {name}')
