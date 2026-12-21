'''Regression tests for auto-resolved training defaults and low-risk optimizations.

Covers:
- explicit configuration values always win over the auto heuristics;
- gradient checkpointing auto-enable against the CUDA free-memory budget;
- token-chunked cross entropy auto threshold and chunk size;
- background prefetch auto default (CUDA 2, CPU 0);
- KDA layer compile flags 'auto' (None) opt-in without overriding explicit values;
- MHA fuse_qkv 'auto' resolution from head_dim and QAT mode;
- the floating-point mask 0/1-vs-additive classification cache;
- pipeline wiring for both SFT and Pretrain.
'''
from unittest import mock

import pytest
import torch
import torch.nn as nn

from codon.block.attention.kda import KimiDeltaAttention
from codon.block.attention.mha import MultiHeadAttention
from codon.ops.attention import (
    _MASK_BINARY_CACHE, _float_mask_is_binary, apply_attention,
)
from codon.pipeline.base import (
    enable_auto_kda_compile, model_geometry, resolve_ce_chunk_size,
    resolve_gradient_checkpointing, resolve_prefetch_batches,
)


class _GeometryModel(nn.Module):
    def __init__(self, vocab=1000, hidden=32, layers=2):
        super().__init__()
        self.vocab_size = vocab
        self.model_dim = hidden
        self.num_layers = layers
        self.proj = nn.Linear(2, 2)


# ---------------------------------------------------------------------------
# resolve_* helpers
# ---------------------------------------------------------------------------

def test_explicit_values_win_over_auto():
    assert resolve_gradient_checkpointing(True, None, None) is True
    assert resolve_gradient_checkpointing(False, None, None) is False
    assert resolve_ce_chunk_size(7, None) == 7
    assert resolve_ce_chunk_size(0, None) == 0
    assert resolve_prefetch_batches(3, torch.device('cpu')) == 3
    assert resolve_prefetch_batches(0, torch.device('cuda')) == 0
    assert resolve_prefetch_batches(None, torch.device('cuda')) == 2
    assert resolve_prefetch_batches(None, torch.device('cpu')) == 0
    assert resolve_prefetch_batches(None, None) == 0


def test_model_geometry_reads_config_and_modulelist():
    g = model_geometry(_GeometryModel(vocab=128000, hidden=64, layers=5))
    assert g == {'layers': 5, 'hidden': 64, 'vocab': 128000, 'seq_len': 2048}

    from codon.motif.motif_a1 import MotifA1
    small = MotifA1(vocab_size=64, model_dim=16, num_layers=3, num_heads=2,
                    num_kv_heads=1, dropout=0.0)
    g2 = model_geometry(small)
    assert g2['layers'] == 3 and g2['hidden'] == 16 and g2['vocab'] == 64


def test_auto_ce_chunk_threshold_and_size():
    small = _GeometryModel(vocab=1024)
    assert resolve_ce_chunk_size(None, small, batch_size=2, seq_len=128) == 0
    large = _GeometryModel(vocab=128000)
    chunk = resolve_ce_chunk_size(None, large, batch_size=4, seq_len=4096)
    assert chunk == (16 * 1024 * 1024) // (128000 * 2)


def test_auto_gradient_checkpointing_uses_cuda_memory_budget():
    model = _GeometryModel(vocab=1000, hidden=32, layers=2)
    assert resolve_gradient_checkpointing(None, model, torch.device('cpu')) is False

    # Tight budget: parameter + activation estimate exceeds free memory -> enable.
    with mock.patch('torch.cuda.mem_get_info', return_value=(1024, 1024)):
        assert resolve_gradient_checkpointing(
            None, model, torch.device('cuda'), batch_size=1, seq_len=8) is True
    # Plenty of free memory -> keep recomputation off.
    with mock.patch('torch.cuda.mem_get_info', return_value=(10 ** 18, 10 ** 18)):
        assert resolve_gradient_checkpointing(
            None, model, torch.device('cuda'), batch_size=1, seq_len=8) is False


# ---------------------------------------------------------------------------
# KDA layer compile auto opt-in
# ---------------------------------------------------------------------------

class _KdaWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.kda = KimiDeltaAttention(hidden_size=32, num_heads=2)


def test_enable_auto_kda_compile_respects_explicit_flags():
    module = _KdaWrapper()
    kda = module.kda
    assert kda.compile_forward is None and kda.compile_train is None

    with mock.patch('codon.pipeline.base._torch_supports_compile_train', return_value=True):
        counts = enable_auto_kda_compile(module)
    assert counts == {'compile_forward': 1, 'compile_train': 1}
    assert kda.compile_forward is True and kda.compile_train is True

    # Values already set (auto-filled or explicit) are never counted or changed again.
    with mock.patch('codon.pipeline.base._torch_supports_compile_train', return_value=True):
        counts = enable_auto_kda_compile(module)
    assert counts == {'compile_forward': 0, 'compile_train': 0}

    # Explicit False is preserved; unsupported compile-train leaves None untouched.
    other = _KdaWrapper()
    other.kda.compile_forward = False
    with mock.patch('codon.pipeline.base._torch_supports_compile_train', return_value=False):
        counts = enable_auto_kda_compile(other)
    assert counts == {'compile_forward': 0, 'compile_train': 0}
    assert other.kda.compile_forward is False
    assert other.kda.compile_train is None


# ---------------------------------------------------------------------------
# MHA fuse_qkv 'auto'
# ---------------------------------------------------------------------------

def test_mha_fuse_qkv_auto_uses_head_dim_and_qat_mode():
    auto = MultiHeadAttention(hidden_size=256, num_heads=2, num_kv_heads=1,
                              fuse_qkv='auto')
    assert auto.head_dim == 128 and auto.fuse_qkv is True
    assert hasattr(auto, 'qkv_proj')

    small = MultiHeadAttention(hidden_size=128, num_heads=2, num_kv_heads=1,
                               fuse_qkv='auto')
    assert small.head_dim == 64 and small.fuse_qkv is False
    assert hasattr(small, 'q_proj')

    qat = MultiHeadAttention(hidden_size=256, num_heads=2, num_kv_heads=1,
                             fuse_qkv='auto', qat='attn')
    assert qat.fuse_qkv is False

    forced = MultiHeadAttention(hidden_size=128, num_heads=2, num_kv_heads=1,
                                fuse_qkv=True)
    assert forced.fuse_qkv is True and hasattr(forced, 'qkv_proj')


# ---------------------------------------------------------------------------
# Float mask classification cache
# ---------------------------------------------------------------------------

def test_float_mask_classification_cache_and_invalidation():
    _MASK_BINARY_CACHE.clear()
    mask = torch.zeros(2, 1, 1, 4)
    assert _float_mask_is_binary(mask) is True
    assert id(mask) in _MASK_BINARY_CACHE

    # Second query hits the cache without probing max()/min().
    with mock.patch.object(torch.Tensor, 'max',
                           side_effect=AssertionError('cache miss')), \
            mock.patch.object(torch.Tensor, 'min',
                              side_effect=AssertionError('cache miss')):
        assert _float_mask_is_binary(mask) is True

    # In-place mutation bumps _version and forces a re-probe.
    mask[0, 0, 0, 0] = float('-inf')
    assert _float_mask_is_binary(mask) is False

    # Distinct 0/1 and additive masks classify independently.
    assert _float_mask_is_binary(torch.ones(1, 1, 1, 3)) is True
    additive = torch.zeros(1, 1, 1, 3)
    additive[..., 0] = float('-inf')
    assert _float_mask_is_binary(additive) is False
    _MASK_BINARY_CACHE.clear()


def test_apply_attention_caches_float_mask_from_caller_tensor():
    _MASK_BINARY_CACHE.clear()
    torch.manual_seed(0)
    q = torch.randn(2, 2, 4, 8)
    k = torch.randn(2, 2, 4, 8)
    v = torch.randn(2, 2, 4, 8)
    mask = torch.ones(2, 4)                  # 2D float padding mask, all keep
    out = apply_attention(q, k, v, attention_mask=mask, is_causal=False).output
    # The cache key tracks the caller's mask tensor (not the internal view()).
    assert id(mask) in _MASK_BINARY_CACHE
    ref = apply_attention(q, k, v, is_causal=False).output
    assert torch.allclose(out, ref, atol=1e-6)

    # An additive mask declared by the caller skips probing and caching entirely.
    _MASK_BINARY_CACHE.clear()
    additive = torch.zeros(1, 1, 1, 4).masked_fill(
        torch.tensor([True, False, False, False]).view(1, 1, 1, 4), float('-inf'))
    apply_attention(q, k, v, attention_mask=additive, is_causal=False,
                    additive_mask=True)
    assert _MASK_BINARY_CACHE == {}
    _MASK_BINARY_CACHE.clear()


# ---------------------------------------------------------------------------
# Pipeline wiring (SFT / Pretrain)
# ---------------------------------------------------------------------------

class _Fast:
    eos_token_id = 0


class _FakeTokenizer:
    fast_tokenizer = _Fast()


def _tiny_model():
    from codon.motif.motif_a1 import MotifA1
    return MotifA1(
        vocab_size=64, model_dim=16, num_layers=1, num_heads=2,
        num_kv_heads=1, dropout=0.0,
    )


def test_sft_pipeline_resolves_auto_defaults_and_explicit_overrides(tmp_path):
    from codon.pipeline.sft import SFTConfig, SFTPipeline, SFTStage

    def make(**overrides):
        kwargs = dict(
            compiled=False, use_progress=False, save_every_steps=0,
            probe_every_steps=0, ckpt_dir=str(tmp_path), lora=None,
        )
        kwargs.update(overrides)
        return SFTPipeline(_tiny_model(), _FakeTokenizer(),
                           stages=[SFTStage(name='s0', dataset=[], epochs=1)],
                           config=SFTConfig(**kwargs))

    pipe = make()
    assert pipe._gradient_checkpointing is False   # CPU auto -> off
    assert pipe._ce_chunk_size == 0                # tiny model/vocab auto -> off
    assert pipe._prefetch_batches == 0             # CPU auto -> off
    assert pipe._kda_auto_compile == {'compile_forward': 0, 'compile_train': 0}

    forced = make(gradient_checkpointing=True, ce_chunk_size=8, prefetch_batches=1)
    assert forced._gradient_checkpointing is True
    assert forced._ce_chunk_size == 8
    assert forced._prefetch_batches == 1


def test_pretrain_pipeline_resolves_auto_defaults_and_explicit_overrides(tmp_path):
    from codon.pipeline.base import resolve_compile_mode
    from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline

    def make(**overrides):
        kwargs = dict(
            compiled=False, use_progress=False, save_every_steps=0,
            sanity_every_steps=0, ckpt_dir=str(tmp_path),
            base_context=8, target_context=8, global_batch_tokens=64,
        )
        kwargs.update(overrides)
        cfg = PretrainConfig(**kwargs)
        return PretrainPipeline(_tiny_model(), _FakeTokenizer(), cfg), cfg

    pipe, cfg = make()
    assert pipe._gradient_checkpointing is False
    assert pipe._ce_chunk_size == 0
    assert pipe._prefetch_batches == 0
    assert pipe._kda_auto_compile == {'compile_forward': 0, 'compile_train': 0}
    # compile_mode='auto' is resolved before torch.compile (never passed through raw).
    assert pipe._compile_mode == resolve_compile_mode(
        'auto', pipe._model, pipe.device)

    forced, _ = make(gradient_checkpointing=True, ce_chunk_size=8, prefetch_batches=1)
    assert forced._gradient_checkpointing is True
    assert forced._ce_chunk_size == 8
    assert forced._prefetch_batches == 1
