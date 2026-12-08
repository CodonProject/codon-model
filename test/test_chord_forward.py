'''
Tests for MotifChord.forward against the codon/res/codon.j2 placeholder convention.

Covered chain:
    Session(codon.j2) -> <|modality_image_start|><pad>...<end|> / same shape for audio
    Session.to_tensors() -> image_patch_indices / audio_patch_indices
    MotifChord.forward -> x[b, indices] = modality features (sequence length unchanged, positions not shifted)

The vision/audio towers call from_remote() in __init__ to pull remote weights, so tests swap in fake towers:
a fake tower returns the embedding of a known token, so "inject placeholders" must equal "replace the placeholders with that token"
element-wise in the forward pass - one assertion then checks injection position, sequence length and RoPE positions at once.
'''

import os
import sys
import unittest

import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from unittest import mock

from codon.res import LM
from codon.model.cache import ModelCache
from codon.model.sampler import Sampler
from codon.utils.session import Session
from codon.utils.tokens import PackedTokenizer

import codon.motif.chord.model as chord_model
from codon.motif.chord.config import MotifChordConfig
from codon.motif.chord.model import MotifChord


# ---------------------------------------------------------------- fake modality towers

VISION_TOKENS = 6          # the fake vision tower emits 6 rows of features per image
AUDIO_TOKENS = 4           # the fake audio tower emits 4 rows of features per mel chunk
VISION_TARGET = 5          # fake vision features == token_emb.weight[5]
AUDIO_TARGET = 7           # fake audio features == token_emb.weight[7]

_FAKE_WEIGHTS = {}


def _make_fake_projector(key: str, num_tokens: int, target_id: int):
    '''Build a fake modality tower: whatever the input, return num_tokens rows of token_emb[target_id].'''

    class _FakeProjector(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.num_tokens = num_tokens
            self.target_id = target_id

        def forward(self, x):
            weight = _FAKE_WEIGHTS[key]
            emb = weight[self.target_id]
            batch = x.shape[0]
            return emb.view(1, 1, -1).expand(batch, self.num_tokens, -1)

    return _FakeProjector


def build_model(vocab_size: int = 64, dropout: float = 0.0) -> MotifChord:
    config = MotifChordConfig(
        vocab_size=vocab_size,
        model_dim=32,
        num_layers=4,                 # make_layer_pattern requires a multiple of 4
        num_heads=4,
        num_kv_heads=2,
        dropout=dropout,
        gdn_head_k_dim=16,
        vision_dim=8,
        audio_dim=8,
        audio_pool_stride=8,
    )
    vision_cls = _make_fake_projector('vision', VISION_TOKENS, VISION_TARGET)
    audio_cls = _make_fake_projector('audio', AUDIO_TOKENS, AUDIO_TARGET)

    with mock.patch.object(chord_model, 'MotifChordVisionProjector', vision_cls), \
         mock.patch.object(chord_model, 'MotifChordAudioProjector', audio_cls):
        model = MotifChord(config)

    _FAKE_WEIGHTS['vision'] = model.token_emb.weight
    _FAKE_WEIGHTS['audio'] = model.token_emb.weight
    model.eval()
    return model


# ---------------------------------------------------------------- minimal tokenizer

SPECIALS = [
    '<|unk|>', '<|im_start|>', '<|im_end|>', '<|system|>', '<|user|>', '<|model|>',
    '<|thought_start|>', '<|thought_end|>',
    '<|effort_low|>', '<|effort_high|>', '<|effort_max|>',
    '<|modality_image_start|>', '<|modality_image_pad|>', '<|modality_image_end|>',
    '<|modality_audio_start|>', '<|modality_audio_pad|>', '<|modality_audio_end|>',
    '<|pad|>', '[unused_42]',
]
WORDS = ['hello', 'world']


def build_tokenizer() -> PackedTokenizer:
    '''An A2 / chord style vocab plus the real codon.j2 template.'''
    vocab = {tok: i for i, tok in enumerate(SPECIALS + WORDS)}
    raw = Tokenizer(WordLevel(vocab, unk_token='<|unk|>'))
    raw.add_special_tokens(SPECIALS)

    tok = PackedTokenizer(raw)
    with open(LM['jinja'], encoding='utf-8') as f:
        tok.set_chat_template(f.read())
    tok.config['unk_token'] = '<|unk|>'
    tok.config['pad_token'] = '<|pad|>'
    tok.config['eos_token'] = '<|im_end|>'
    return tok


class TestChordPlaceholderForward(unittest.TestCase):
    '''model.py: in-place placeholder injection'''

    PAD = 0

    def setUp(self):
        self.model = build_model()

    def _ids(self, pads=None, length=14):
        ids = torch.randint(8, 64, (1, length))
        if pads:
            for start, count in pads:
                ids[0, start:start + count] = self.PAD
        return ids

    def test_injection_equals_token_replacement(self):
        '''Placeholder injection == replacing the placeholders with the matching tokens (no position shift, same length).'''
        ids = self._ids(pads=[(3, VISION_TOKENS)])
        idx = torch.arange(3, 3 + VISION_TOKENS).unsqueeze(0)
        image = torch.randn(3, 32, 32)

        with torch.no_grad():
            injected = self.model(
                input_ids=ids, images=[image], image_patch_indices=idx
            ).logits

            replaced_ids = ids.clone()
            replaced_ids[0, 3:3 + VISION_TOKENS] = VISION_TARGET
            replaced = self.model(input_ids=replaced_ids).logits

            without = self.model(input_ids=ids).logits

        self.assertEqual(injected.shape, (1, ids.shape[1], self.model.config.vocab_size))
        self.assertTrue(torch.allclose(injected, replaced, atol=1e-6))
        self.assertFalse(torch.allclose(injected, without))

    def test_image_patch_id_scan_matches_explicit_indices(self):
        '''With only image_patch_id given, the positions forward discovers itself must match explicit indices.'''
        ids = self._ids(pads=[(2, VISION_TOKENS)])
        idx = torch.arange(2, 2 + VISION_TOKENS).unsqueeze(0)
        image = torch.randn(3, 32, 32)

        with torch.no_grad():
            explicit = self.model(
                input_ids=ids, images=[image], image_patch_indices=idx
            ).logits
            scanned = self.model(
                input_ids=ids, images=[image], image_patch_id=self.PAD
            ).logits

        self.assertTrue(torch.allclose(explicit, scanned))

    def test_batched_nested_images(self):
        '''One image per batch row: each row writes to its own placeholder positions.'''
        ids = torch.full((2, 16), 9)
        starts = (2, 5)
        rows = []
        for b, start in enumerate(starts):
            ids[b, start:start + VISION_TOKENS] = self.PAD
            rows.append(list(range(start, start + VISION_TOKENS)))
        indices = torch.tensor(rows)
        images = [[torch.randn(3, 32, 32)] for _ in range(2)]

        with torch.no_grad():
            injected = self.model(
                input_ids=ids, images=images, image_patch_indices=indices
            ).logits

            replaced_ids = ids.clone()
            replaced_ids[ids == self.PAD] = VISION_TARGET
            replaced = self.model(input_ids=replaced_ids).logits

        self.assertTrue(torch.allclose(injected, replaced, atol=1e-6))

    def test_flat_image_list_broadcasts_over_batch(self):
        '''A flat list (one image) broadcasts across the batch, as if every row got the same image.'''
        ids = torch.full((2, 16), 9)
        rows = []
        for b in range(2):
            ids[b, 3:3 + VISION_TOKENS] = self.PAD
            rows.append(list(range(3, 3 + VISION_TOKENS)))
        indices = torch.tensor(rows)
        image = torch.randn(3, 32, 32)

        with torch.no_grad():
            flat = self.model(
                input_ids=ids, images=[image], image_patch_indices=indices
            ).logits
            nested = self.model(
                input_ids=ids, images=[[image], [image]], image_patch_indices=indices
            ).logits

        self.assertTrue(torch.allclose(flat, nested))

    def test_audio_injection_matches_token_replacement(self):
        ids = self._ids(pads=[(4, AUDIO_TOKENS)])
        idx = torch.arange(4, 4 + AUDIO_TOKENS).unsqueeze(0)
        mel = torch.randn(80, 64)

        with torch.no_grad():
            injected = self.model(
                input_ids=ids, audios=[mel], audio_patch_indices=idx
            ).logits

            replaced_ids = ids.clone()
            replaced_ids[0, 4:4 + AUDIO_TOKENS] = AUDIO_TARGET
            replaced = self.model(input_ids=replaced_ids).logits

        self.assertTrue(torch.allclose(injected, replaced, atol=1e-6))

    def test_scan_patch_indices_pads_uneven_rows(self):
        ids = torch.full((2, 10), 9)
        ids[0, 2:5] = self.PAD
        ids[1, 4] = self.PAD

        scanned = MotifChord._scan_patch_indices(ids, self.PAD)

        self.assertEqual(scanned.tolist(), [[2, 3, 4], [4, -1, -1]])

    def test_patch_count_mismatch_raises(self):
        '''Raise when the placeholder count and the feature-row count differ, instead of truncating silently.'''
        ids = self._ids(pads=[(3, VISION_TOKENS - 1)])
        idx = torch.arange(3, 3 + VISION_TOKENS - 1).unsqueeze(0)

        with self.assertRaises(ValueError):
            self.model(
                input_ids=ids, images=[torch.randn(3, 32, 32)], image_patch_indices=idx
            )

    def test_indices_without_modality_raises(self):
        ids = self._ids(pads=[(3, VISION_TOKENS)])
        idx = torch.arange(3, 3 + VISION_TOKENS).unsqueeze(0)

        with self.assertRaises(ValueError):
            self.model(input_ids=ids, image_patch_indices=idx)

    def test_image_without_placeholder_raises(self):
        ids = self._ids()          # no placeholders
        with self.assertRaises(ValueError):
            self.model(
                input_ids=ids,
                images=[torch.randn(3, 32, 32)],
                image_patch_indices=torch.full((1, 0), -1),
            )

    def test_cache_reuse_matches_full_forward(self):
        '''Prefill injects the modality and decode reuses the cache; the last-position logits must match a full forward.'''
        ids = self._ids(pads=[(3, VISION_TOKENS)])
        idx = torch.arange(3, 3 + VISION_TOKENS).unsqueeze(0)
        image = torch.randn(3, 32, 32)
        next_token = torch.tensor([[11]])

        cache = ModelCache()
        with torch.no_grad():
            prefill = self.model(
                input_ids=ids, images=[image], image_patch_indices=idx,
                past_key_values=cache,
            )
            prefill_len = cache.seq_length
            step = self.model(
                input_ids=next_token, start_pos=cache.seq_length, past_key_values=cache,
            )
            full = self.model(
                input_ids=torch.cat([ids, next_token], dim=1),
                images=[image], image_patch_indices=idx,
            )

        self.assertEqual(prefill_len, ids.shape[1])
        self.assertEqual(cache.seq_length, ids.shape[1] + 1)
        self.assertTrue(torch.allclose(
            step.logits[:, -1, :], full.logits[:, -1, :], atol=1e-3, rtol=1e-3
        ))
        self.assertEqual(prefill.logits.shape[:2], (1, ids.shape[1]))

    def test_cache_layer_lengths_agree_across_hybrid_layers(self):
        '''The GDN (step count) and GQA (KV length) layer caches must report the same seq_length.'''
        ids = self._ids(pads=[(3, VISION_TOKENS)])
        idx = torch.arange(3, 3 + VISION_TOKENS).unsqueeze(0)
        cache = ModelCache()
        layers = len(self.model.decoder)

        with torch.no_grad():
            self.model(
                input_ids=ids, images=[torch.randn(3, 32, 32)],
                image_patch_indices=idx, past_key_values=cache,
            )
            lengths = [cache[i].seq_length for i in range(layers)]

            self.model(
                input_ids=torch.tensor([[11]]),
                start_pos=cache.seq_length, past_key_values=cache,
            )
            lengths_after = [cache[i].seq_length for i in range(layers)]

        self.assertEqual(lengths, [ids.shape[1]] * layers)
        self.assertEqual(lengths_after, [ids.shape[1] + 1] * layers)
        # Mixed architecture: the first 3 layers are GDN, the 4th is GQA (make_layer_pattern)
        self.assertEqual(type(cache[0]).__name__, 'GatedDeltaAttentionLayerCache')
        self.assertEqual(type(cache[layers - 1]).__name__, 'KVLayerCache')

    def test_cache_with_attention_mask_matches_full_forward(self):
        '''The chat() path: prefill carries a mask and injects the modality, decode passes no mask.'''
        ids = self._ids(pads=[(3, VISION_TOKENS)])
        idx = torch.arange(3, 3 + VISION_TOKENS).unsqueeze(0)
        image = torch.randn(3, 32, 32)
        next_token = torch.tensor([[11]])

        cache = ModelCache()
        with torch.no_grad():
            self.model(
                input_ids=ids, images=[image], image_patch_indices=idx,
                mask=torch.ones(1, ids.shape[1], dtype=torch.long),
                past_key_values=cache,
            )
            step = self.model(
                input_ids=next_token, start_pos=cache.seq_length, past_key_values=cache,
            )
            full = self.model(
                input_ids=torch.cat([ids, next_token], dim=1),
                images=[image], image_patch_indices=idx,
                mask=torch.ones(1, ids.shape[1] + 1, dtype=torch.long),
            )

        self.assertTrue(torch.allclose(
            step.logits[:, -1, :], full.logits[:, -1, :], atol=1e-3, rtol=1e-3
        ))

    def test_batched_cache_matches_full_forward(self):
        '''B=2 with one image each plus token-by-token decoding from the cache: the last logits still match a full forward.'''
        ids = torch.full((2, 16), 9)
        rows = []
        for b, start in enumerate((2, 5)):
            ids[b, start:start + VISION_TOKENS] = self.PAD
            rows.append(list(range(start, start + VISION_TOKENS)))
        indices = torch.tensor(rows)
        images = [[torch.randn(3, 32, 32)] for _ in range(2)]
        next_tokens = torch.tensor([[11], [12]])

        cache = ModelCache()
        with torch.no_grad():
            self.model(
                input_ids=ids, images=images, image_patch_indices=indices,
                past_key_values=cache,
            )
            step = self.model(
                input_ids=next_tokens, start_pos=cache.seq_length, past_key_values=cache,
            )
            full = self.model(
                input_ids=torch.cat([ids, next_tokens], dim=1),
                images=images, image_patch_indices=indices,
            )

        self.assertTrue(torch.allclose(
            step.logits[:, -1, :], full.logits[:, -1, :], atol=1e-3, rtol=1e-3
        ))

    def test_incremental_prefill_with_new_image_matches_full_forward(self):
        '''Two incremental prefills (the second with a new image) equal one full forward pass.'''
        image_a, image_b = torch.randn(3, 32, 32), torch.randn(3, 32, 32)

        first = torch.tensor([[9, 10, self.PAD, self.PAD, self.PAD, self.PAD, self.PAD, self.PAD, 11]])
        second = torch.tensor([[12, self.PAD, self.PAD, self.PAD, self.PAD, self.PAD, self.PAD, 13]])

        idx_first = torch.arange(2, 2 + VISION_TOKENS).unsqueeze(0)
        idx_second = torch.arange(1, 1 + VISION_TOKENS).unsqueeze(0)

        cache = ModelCache()
        with torch.no_grad():
            self.model(
                input_ids=first, images=[image_a], image_patch_indices=idx_first,
                past_key_values=cache,
            )
            first_len = cache.seq_length
            second_out = self.model(
                input_ids=second, images=[image_b], image_patch_indices=idx_second,
                start_pos=cache.seq_length, past_key_values=cache,
            )

            full_ids = torch.cat([first, second], dim=1)
            full_indices = torch.cat(
                [idx_first, idx_second + first.shape[1]], dim=1
            )
            full = self.model(
                input_ids=full_ids, images=[image_a, image_b],
                image_patch_indices=full_indices,
            )

        self.assertEqual(first_len, first.shape[1])
        self.assertEqual(cache.seq_length, first.shape[1] + second.shape[1])
        self.assertTrue(torch.allclose(
            second_out.logits[:, -1, :], full.logits[:, -1, :], atol=1e-3, rtol=1e-3
        ))

    def test_generate_resumes_from_non_empty_cache(self):
        '''When generate receives a non-empty cache it continues from the cache length instead of resetting positions to 0.'''
        first = torch.tensor([[9, 10, self.PAD, self.PAD, self.PAD, self.PAD, self.PAD, self.PAD, 11]])
        second = torch.tensor([[12, 13, 14]])
        idx_first = torch.arange(2, 2 + VISION_TOKENS).unsqueeze(0)
        image = torch.randn(3, 32, 32)

        cache = ModelCache()
        with torch.no_grad():
            self.model(
                input_ids=first, images=[image], image_patch_indices=idx_first,
                past_key_values=cache,
            )
            cached_len = cache.seq_length

        out = self.model.generate(
            input_ids=second,
            max_new_tokens=2,
            sampler=Sampler(temperature=0.7),
            past_key_values=cache,
        )

        self.assertEqual(out.shape, (1, second.shape[1] + 2))
        self.assertEqual(cache.seq_length, cached_len + second.shape[1] + 2 - 1)

    def test_history_modality_not_needed_when_cache_is_retained(self):
        '''
        When continuing from a cache the historical images do **not** have to be passed again: the K/V at the image positions is already cached,
        so the second round does not even call the vision tower.
        '''
        image = torch.randn(3, 32, 32)
        chunk1 = torch.tensor([[9, 10, self.PAD, self.PAD, self.PAD,
                                self.PAD, self.PAD, self.PAD, 11]])
        chunk2 = torch.tensor([[12, 13, 14]])
        idx1 = torch.arange(2, 2 + VISION_TOKENS).unsqueeze(0)

        # Count vision-tower calls: the second round must not re-encode the historical image
        vision = self.model.vision
        counter = {'n': 0}

        class _Counting(torch.nn.Module):
            def forward(self, x):
                counter['n'] += 1
                return vision(x)

        self.model.vision = _Counting()

        cache = ModelCache()
        with torch.no_grad():
            self.model(
                input_ids=chunk1, images=[image], image_patch_indices=idx1,
                past_key_values=cache,
            )
            self.assertEqual(counter['n'], 1)

            # Second round: feed the new tokens only, with no historical image and no image at all
            turn2 = self.model(
                input_ids=chunk2, start_pos=cache.seq_length, past_key_values=cache,
            )

            # Reference: full recompute (historical image supplied as usual)
            full = self.model(
                input_ids=torch.cat([chunk1, chunk2], dim=1),
                images=[image], image_patch_indices=idx1,
            )

        self.assertEqual(counter['n'], 2)          # one of them comes from the reference full recompute
        self.assertTrue(torch.allclose(
            turn2.logits[:, -1, :], full.logits[:, -1, :], atol=1e-3, rtol=1e-3
        ))

        # Conversely: passing the historical image again in round two is treated as "chunk2 brings its own image", and chunk2 has no placeholders
        # -> this must raise explicitly instead of silently injecting twice or silently ignoring.
        with self.assertRaises(ValueError):
            self.model(
                input_ids=chunk2,
                images=[image],
                image_patch_indices=torch.full((1, 0), -1, dtype=torch.long),
                start_pos=cache.seq_length,
                past_key_values=cache,
            )

    def test_generate_prefill_decode(self):
        ids = self._ids(pads=[(3, VISION_TOKENS)])
        idx = torch.arange(3, 3 + VISION_TOKENS).unsqueeze(0)
        image = torch.randn(3, 32, 32)

        out = self.model.generate(
            input_ids=ids,
            images=[image],
            image_patch_indices=idx,
            max_new_tokens=3,
            sampler=Sampler(temperature=0.7),
        )

        self.assertEqual(out.shape, (1, ids.shape[1] + 3))
        self.assertTrue(torch.equal(out[:, :ids.shape[1]], ids))

    def test_meta_declares_modalities(self):
        self.assertTrue(MotifChord.meta.supports_image)
        self.assertTrue(MotifChord.meta.supports_audio)
        self.assertTrue(MotifChord.meta.supports_thinking)
        self.assertFalse(MotifChord.meta.supports_tool)
        self.assertEqual(MotifChord.audio_subtypes, ('speech', 'music'))
        self.assertTrue(MotifChord.meta.supports_audio_subtype('音乐'))
        self.assertFalse(MotifChord.meta.supports_audio_subtype('general'))


class TestChatCacheIntegration(unittest.TestCase):
    '''utils/generate.chat + MotifChord + ModelCache: the modality is injected at prefill only and positions continue from the cache.'''

    def test_chat_drives_modelcache_positions(self):
        from codon.utils.generate import chat

        tokenizer = build_tokenizer()
        model = build_model(vocab_size=tokenizer.vocab_size)

        # 32x48 -> (32//16) * (48//16) = 6 == VISION_TOKENS
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': torch.randn(3, 32, 48)},
            {'type': 'text', 'text': 'hello'},
        ]}]

        calls = []
        forward = model.forward

        def spy(*args, **kwargs):
            calls.append({
                'start_pos': kwargs.get('start_pos'),
                'seq_len': int(kwargs['input_ids'].shape[1]),
                'images': kwargs.get('images'),
                'mask': kwargs.get('mask'),
            })
            return forward(*args, **kwargs)

        model.forward = spy                     # instance attribute, not registered as a submodule
        chunks = list(chat(
            model=model,
            tokenizer=tokenizer,
            device=torch.device('cpu'),
            messages=messages,
            max_new_tokens=3,
            enable_thinking=False,
        ))

        self.assertGreaterEqual(len(calls), 2)
        prefill = calls[0]
        self.assertEqual(prefill['start_pos'], 0)
        self.assertIsNotNone(prefill['images'])          # modality only at prefill
        self.assertIsNotNone(prefill['mask'])
        self.assertEqual(prefill['images'][0].shape[-2:], (32, 48))

        # Decode steps: one token at a time, positions strictly increasing with ModelCache.seq_length (never recomputed from scratch)
        for offset, call in enumerate(calls[1:], start=1):
            self.assertEqual(call['seq_len'], 1)
            self.assertIsNone(call['images'])
            self.assertIsNone(call['mask'])
            self.assertEqual(call['start_pos'], prefill['seq_len'] + offset - 1)

        self.assertIn(chunks[-1].finish_reason, ('stop', 'length'))

    def test_chat_cache_logits_match_no_cache_reference(self):
        '''chat's step-wise logits from ModelCache match a per-step full recompute without cache, bit for bit.'''
        from codon.utils.generate import chat

        tokenizer = build_tokenizer()
        model = build_model(vocab_size=tokenizer.vocab_size)
        image = torch.randn(3, 32, 48)
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': 'hello'},
        ]}]

        recorded = []
        forward = model.forward

        def spy(*args, **kwargs):
            out = forward(*args, **kwargs)
            recorded.append({
                'input_ids': kwargs['input_ids'].clone(),
                'logits': out.logits[:, -1, :].clone(),
                'image_patch_indices': kwargs.get('image_patch_indices'),
            })
            return out

        model.forward = spy
        list(chat(
            model=model, tokenizer=tokenizer, device=torch.device('cpu'),
            messages=messages, max_new_tokens=4, enable_thinking=False,
        ))
        model.forward = forward

        self.assertGreaterEqual(len(recorded), 2)
        prefill = recorded[0]
        prompt_len = int(prefill['input_ids'].shape[1])

        # Rebuild the full token sequence from what the cache path actually processed
        sequence = prefill['input_ids']
        for call in recorded[1:]:
            sequence = torch.cat([sequence, call['input_ids']], dim=1)

        modal = {
            'images': [image],
            'image_patch_indices': prefill['image_patch_indices'],
        }
        with torch.no_grad():
            for step, call in enumerate(recorded):
                prefix = sequence[:, :prompt_len + step]
                reference = forward(
                    input_ids=prefix,
                    mask=torch.ones(1, prefix.shape[1], dtype=torch.long),
                    **modal,
                ).logits[:, -1, :]
                self.assertTrue(
                    torch.allclose(call['logits'], reference, atol=1e-3, rtol=1e-3),
                    f'step {step}: cache logits differ from the full recompute',
                )


class TestSessionCodonTemplate(unittest.TestCase):
    '''session.py: codon.j2 triple-token placeholder expansion plus the modality capability switches'''

    def setUp(self):
        self.tok = build_tokenizer()

    def _ids_of(self):
        return {
            name: self.tok.token_to_id(f'<|modality_{name}|>')
            for name in ('image_start', 'image_pad', 'image_end',
                         'audio_start', 'audio_pad', 'audio_end')
        }

    def test_image_and_audio_placeholders_expand(self):
        ids_of = self._ids_of()
        session = Session(self.tok, patch_size=16, audio_pool_stride=8)

        image = torch.randn(3, 32, 48)      # (32//16) * (48//16) = 2 * 3 = 6
        mel = torch.randn(80, 64)           # ((64-1)//2+1)//8 = 32//8 = 4

        session.add_message({'role': 'user', 'content': [
            {'type': 'image', 'image': image},
            {'type': 'audio', 'audio': mel},
            {'type': 'text', 'text': 'hello'},
        ]})
        t = session.to_tensors(device='cpu', batch_dim=True)
        seq = t['input_ids'][0].tolist()

        img_start = seq.index(ids_of['image_start'])
        img_end = seq.index(ids_of['image_end'])
        between = seq[img_start + 1:img_end]
        self.assertEqual(len(between), 6)
        self.assertTrue(all(tok == ids_of['image_pad'] for tok in between))

        aud_start = seq.index(ids_of['audio_start'])
        aud_end = seq.index(ids_of['audio_end'])
        between = seq[aud_start + 1:aud_end]
        self.assertEqual(len(between), 4)
        self.assertTrue(all(tok == ids_of['audio_pad'] for tok in between))

        self.assertEqual(
            t['image_patch_indices'][0].tolist(),
            list(range(img_start + 1, img_end)),
        )
        self.assertEqual(
            t['audio_patch_indices'][0].tolist(),
            list(range(aud_start + 1, aud_end)),
        )

        # Placeholder tokens do not contribute to the language-modeling loss
        for idx in t['image_patch_indices'][0].tolist() + t['audio_patch_indices'][0].tolist():
            self.assertEqual(int(t['labels'][0][idx]), -100)
            self.assertEqual(int(t['attention_mask'][0][idx]), 1)

        self.assertEqual(len(t['images']), 1)
        self.assertEqual(len(t['audios']), 1)
        self.assertTrue(torch.equal(t['images'][0], image))
        self.assertTrue(torch.equal(t['audios'][0], mel))

    def test_model_consumes_session_output(self):
        '''Session.to_tensors() -> MotifChord.forward runs end to end (placeholder count matches the fake tower output).'''
        session = Session(self.tok, patch_size=16, audio_pool_stride=8)
        session.add_message({'role': 'user', 'content': [
            {'type': 'image', 'image': torch.randn(3, 32, 48)},   # (32//16) * (48//16) = 6
            {'type': 'audio', 'audio': torch.randn(80, 64)},      # 4
            {'type': 'text', 'text': 'world'},
        ]})
        session.add_generation_prompt(enable_thinking=False)
        t = session.to_tensors(device='cpu', batch_dim=True)

        model = build_model(vocab_size=self.tok.vocab_size)
        with torch.no_grad():
            out = model(
                input_ids=t['input_ids'],
                images=t['images'],
                image_patch_indices=t['image_patch_indices'],
                audios=t['audios'],
                audio_patch_indices=t['audio_patch_indices'],
                mask=t['attention_mask'],
            )

        self.assertEqual(out.logits.shape, (1, t['input_ids'].shape[1], self.tok.vocab_size))

    def test_capability_switch_off_renders_fallback_text(self):
        '''With image_capab=False the template renders the "unsupported" fallback text and emits no placeholders.'''
        session = Session(self.tok, patch_size=16, image_capab=False)
        session.add_message({'role': 'user', 'content': [
            {'type': 'image', 'image': torch.randn(3, 32, 32)},
        ]})

        seq = session.input_ids
        self.assertNotIn(self.tok.token_to_id('<|modality_image_start|>'), seq)
        self.assertNotIn(self.tok.token_to_id('<|modality_image_pad|>'), seq)
        self.assertEqual(session.to_tensors()['image_patch_indices'].numel(), 0)

        between = seq[
            seq.index(session.token_id('user')) + 1: seq.index(session.token_id('im_end'))
        ]
        self.assertEqual(len(between), 1)      # fallback text (unk in the toy vocab)

    def test_audio_capability_auto_on(self):
        '''A message carrying mel features renders audio placeholders automatically through "audio supported".'''
        session = Session(self.tok, audio_pool_stride=8)
        session.add_message({'role': 'user', 'content': [
            {'type': 'audio', 'audio': torch.randn(80, 64)},
        ]})

        self.assertIn('<|modality_audio_start|>', session.decode())
        self.assertEqual(session.to_tensors()['audio_patch_indices'].numel(), 4)

    def test_text_only_message_has_no_placeholders(self):
        session = Session(self.tok, patch_size=16, audio_pool_stride=8)
        session.add_message({'role': 'user', 'content': 'hello world'})
        t = session.to_tensors()

        self.assertEqual(t['image_patch_indices'].numel(), 0)
        self.assertEqual(t['audio_patch_indices'].numel(), 0)
        self.assertEqual(t['images'], [])
        self.assertEqual(t['audios'], [])

    def test_legacy_two_token_image_form_still_expands(self):
        '''The legacy <start><end> pair form still inserts patches in between as before.'''
        template = (
            "{% for m in messages %}<|im_start|><|user|>"
            "{% if m['content'] is string %}{{ m['content'] }}{% else %}"
            "{% for it in m['content'] %}"
            "{% if it['type'] == 'image' %}<|modality_image_start|><|modality_image_end|>"
            "{% else %}{{ it['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>"
            "{% endfor %}"
        )
        tok = build_tokenizer()
        tok.set_chat_template(template)
        session = Session(tok, patch_size=16)
        session.add_message({'role': 'user', 'content': [
            {'type': 'image', 'image': torch.randn(3, 32, 48)},
        ]})
        t = session.to_tensors()

        self.assertEqual(t['image_patch_indices'].numel(), 6)


class TestAudioTokenCount(unittest.TestCase):
    '''The Session's audio placeholder count matches the real Whisper Tiny + pooling output.'''

    def test_matches_whisper_tiny_pool(self):
        from codon.impl.whisper_tiny import WhisperTinyAudioEncoder

        encoder = WhisperTinyAudioEncoder(pool_stride=8)
        encoder.eval()
        session = Session(build_tokenizer(), audio_pool_stride=8)

        for frames in (3000, 1600, 64):
            with torch.no_grad():
                feats, _ = encoder(torch.randn(1, 80, frames))
            self.assertEqual(
                feats.shape[1],
                session._audio_token_count(torch.randn(80, frames)),
                msg=f'frames={frames}',
            )

        with torch.no_grad():
            feats, _ = encoder(torch.randn(1, 80, 3000))
        self.assertEqual(feats.shape[1], 187)          # 30s -> 187, as documented

        mel = torch.randn(80, 64)
        self.assertEqual(Session(build_tokenizer(), audio_pool_stride=1)._audio_token_count(mel), 32)
        self.assertEqual(Session(build_tokenizer(), audio_pool_stride=8)._audio_token_count(mel), 4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
