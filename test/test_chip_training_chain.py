'''Checks for the ChipLM training-chain optimizations (start/ scripts + data).'''
import os
import sys

import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from codon.data.chunked import ChunkedTokenStream  # noqa: E402
from codon.data.text import TextFileDataset  # noqa: E402
from codon.pipeline.base import supports_fused_linear_ce  # noqa: E402
from codon.utils.plan import ContextTrainingPlanner  # noqa: E402
from start.build_decoder import ChipLM, checkpoint_uses_legacy_qkv  # noqa: E402


class _CharTokenizer:
    '''Minimal tokenizer: letter a -> 1, b -> 2, ...'''

    def encode(self, text, apply_safe_rule=False, add_special_tokens=False):
        return [ord(ch) - ord('a') + 1 for ch in text]


def _small_chip_lm(**kwargs):
    defaults = dict(
        vocab_size=256,
        model_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        hidden_dim=128,
        engram_layers=(1,),
        engram_ngram_orders=(2,),
        engram_num_heads=2,
        engram_head_dim=16,
        engram_table_size=53,
    )
    defaults.update(kwargs)
    return ChipLM(**defaults)


def test_chip_lm_supports_fused_linear_ce_contract():
    model = _small_chip_lm().eval()
    assert supports_fused_linear_ce(model)
    assert model.proj_out.weight is model.lm_head.weight
    # proj_out must not add a duplicated state-dict entry for the tied weight.
    state_keys = model.state_dict().keys()
    assert 'lm_head.weight' in state_keys
    assert 'proj_out.weight' not in state_keys

    ids = torch.randint(0, model.vocab_size, (2, 8))
    with torch.no_grad():
        full = model(ids)
        hidden = model(ids, return_last_hidden=True)
    assert full.logits is not None and full.logits.shape == (2, 8, model.vocab_size)
    assert hidden.logits is None
    assert hidden.last_hidden_state.shape == (2, 8, 64)
    assert torch.allclose(
        model.proj_out(hidden.last_hidden_state), full.logits, atol=1e-5)


def test_chip_lm_fused_qkv_migrates_legacy_state_dict():
    fused = _small_chip_lm()
    plain = _small_chip_lm(fuse_qkv=False)
    hidden, kv_dim = 64, 32
    legacy = {}
    for key, tensor in fused.state_dict().items():
        for part in ('weight', 'bias'):
            marker = f'attn.qkv_proj.{part}'
            if key.endswith(marker):
                prefix = key[:-len(marker)]
                q, k, v = tensor.split([hidden, kv_dim, kv_dim], dim=0)
                legacy[f'{prefix}attn.q_proj.{part}'] = q
                legacy[f'{prefix}attn.k_proj.{part}'] = k
                legacy[f'{prefix}attn.v_proj.{part}'] = v
                break
        else:
            legacy[key] = tensor
    assert not any('qkv_proj' in key for key in legacy)
    fused.load_state_dict(legacy, strict=True)
    plain.load_state_dict(legacy, strict=True)
    assert any('attn.qkv_proj.weight' in key for key in fused.state_dict())
    fused.eval()
    plain.eval()
    ids = torch.randint(0, fused.vocab_size, (2, 16))
    with torch.no_grad():
        assert torch.allclose(fused(ids).logits, plain(ids).logits, atol=1e-5)
    fused2 = _small_chip_lm()
    fused2.load_state_dict(fused.state_dict(), strict=True)


def test_text_file_dataset_segment_false_returns_whole_document_tokens(tmp_path):
    (tmp_path / 'a.txt').write_text('abcd', encoding='utf-8')
    (tmp_path / 'b.txt').write_text('ef', encoding='utf-8')
    tokenizer = _CharTokenizer()

    whole = TextFileDataset(
        str(tmp_path), tokenizer=tokenizer, seq_len=2, drop_last=False, segment=False)
    assert whole[0] == [1, 2, 3, 4]
    assert whole[1] == [5, 6]
    assert whole.state_dict()['segment'] is False

    segmented = TextFileDataset(
        str(tmp_path), tokenizer=tokenizer, seq_len=2, drop_last=False)
    assert segmented[0] == [[1, 2], [3, 4]]
    assert segmented.state_dict()['segment'] is True

    restored = TextFileDataset(
        str(tmp_path), tokenizer=tokenizer, seq_len=2, drop_last=False, segment=False)
    restored.load_state_dict(whole.state_dict())
    assert restored.segment is False and restored[0] == [1, 2, 3, 4]


def test_chunked_stream_adds_one_eos_per_document_with_flat_items(tmp_path):
    (tmp_path / 'a.txt').write_text('abcd', encoding='utf-8')
    (tmp_path / 'b.txt').write_text('ef', encoding='utf-8')
    dataset = TextFileDataset(
        str(tmp_path), tokenizer=_CharTokenizer(), seq_len=2,
        drop_last=False, segment=False)
    stream = ChunkedTokenStream(
        dataset, chunk_len=8, batch_size=1, seq_len=7, eos_token_id=99)
    chunks = list(stream.iter_from(0))
    assert len(chunks) == 1
    inputs, labels = chunks[0]
    assert inputs.tolist() == [[1, 2, 3, 4, 99, 5, 6]]
    assert labels.tolist() == [[2, 3, 4, 99, 5, 6, 99]]


def test_planner_rounds_batch_size_instead_of_losing_a_sequence():
    planner = ContextTrainingPlanner(None, global_batch_tokens=16384)
    stage = planner._create_stage('x', seq_len=2048, target_tokens=1_000_000)
    assert stage.batch_size == 8
    assert stage.chunk_len == 8 * 2049
    small = ContextTrainingPlanner(None, global_batch_tokens=2048)
    assert small._create_stage('x', seq_len=2048, target_tokens=1000).batch_size == 1


def test_legacy_qkv_checkpoint_detection(tmp_path):
    legacy = {'decoder.layers.0.attn.q_proj.weight': torch.zeros(2, 2)}
    payload = {'__pipeline__': True, 'payload': {'model': legacy}}
    path = tmp_path / 'last.pt'
    torch.save(payload, path)
    assert checkpoint_uses_legacy_qkv(path)

    fused = {'decoder.layers.0.attn.qkv_proj.weight': torch.zeros(3, 2)}
    torch.save({'__pipeline__': True, 'payload': {'model': fused}}, path)
    assert not checkpoint_uses_legacy_qkv(path)

    plain = {'decoder.layers.0.attn.q_proj.weight': torch.zeros(2, 2)}
    torch.save(plain, path)
    assert checkpoint_uses_legacy_qkv(path)


def test_chip_lm_migrates_single_engram_to_first_layer():
    old = _small_chip_lm(engram_layers=(1,))
    new = _small_chip_lm(engram_layers=(0,)).eval()
    old_state = old.state_dict()
    assert any(key.startswith('decoder.layers.2.') and '.tables' in key for key in old_state)
    assert any(key.startswith('decoder.layers.1.') and '.tables' in key for key in new.state_dict())

    new.load_state_dict(old_state, strict=True)
    assert any(key.startswith('decoder.layers.2.') and '.tables' in key for key in old_state)
    new_state = new.state_dict()
    for old_key, tensor in old_state.items():
        if not old_key.startswith('decoder.layers.'):
            continue
        prefix, rest = old_key.split('.layers.', 1)
        idx, suffix = rest.split('.', 1)
        idx = int(idx)
        if idx == 2:  # the Engram module (old Stack index 2)
            new_idx = 1
        elif idx == 0:  # decoder layer 0
            new_idx = 0
        else:  # decoder layer 1
            new_idx = idx + 1
        assert torch.equal(tensor, new_state[f'{prefix}.layers.{new_idx}.{suffix}'])
    old.eval()
    new.eval()
    ids = torch.randint(0, old.vocab_size, (2, 12))
    with torch.no_grad():
        assert new(ids).logits.shape == (2, 12, new.vocab_size)

    # Loading an already-migrated state dict is a no-op.
    new.load_state_dict(new.state_dict(), strict=True)
