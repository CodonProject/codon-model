'''
Forced-JSON compatibility tests under the new vocab (codon/res style, e.g. chord.zip in the repo).

chord.zip is an A2 vocab: every special token uses the `<|...|>` style (`<|thought_end|>` /
`<|tool_name_divider|>` / `<|im_end|>`...), and **no** A1-style `[cot_end]` / `[im_end]`.

    python test/test_json_chord_vocab.py

Covered:
1. Session / resolve_token_id resolve both token styles by logical name;
2. the forced-JSON vocab excludes all codon/res reserved tokens (including <|tool_name_divider|>);
3. under the chord vocab chat() locates the end of the thinking block correctly -> JSON is forced only in the answer block,
   structure tokens never leak into the text, and the reply ends with <|im_end|>.
'''

import os
import sys
import json

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import unittest

import torch

from codon.utils.tokens import PackedTokenizer
from codon.utils.session import Session, resolve_token_id, resolve_token_name, token_name_table
from codon.model.grammar import JSONConstraint, TokenVocab, build_json_constraint
from codon.model.sampler import Sampler
from codon.model.cache import ModelCache
from codon.model.types.language import CausalLanguageModelOutput
from codon.utils.generate import chat

CHORD_PATH = os.path.join(project_root, 'chord.zip')

SPEC_TOKENS = [
    '<|im_start|>', '<|im_end|>', '<|system|>', '<|user|>', '<|model|>', '<|tool_response|>',
    '<|thought_start|>', '<|effort_low|>', '<|effort_high|>', '<|effort_max|>', '<|thought_end|>',
    '<|tool_call_start|>', '<|tool_call_end|>', '<|tool_name_divider|>',
    '<|modality_image_start|>', '<|modality_image_pad|>', '<|modality_image_end|>',
    '<|modality_audio_start|>', '<|modality_audio_pad|>', '<|modality_audio_end|>',
    '<|modality_video_start|>', '<|modality_video_pad|>', '<|modality_video_end|>',
    '<|fim_prefix|>', '<|fim_suffix|>', '<|fim_middle|>', '<|safe_escape|>',
    '<|pad|>', '<|unk|>', '<|sep|>',
]


def load_tokenizer():
    return PackedTokenizer(CHORD_PATH)


class _ScriptedModel:
    '''A fake model that emits logits from a script: the n-th forward boosts script[n].'''

    def __init__(self, script, vocab_size):
        self.script = list(script)
        self.vocab_size = vocab_size
        self.step = 0

    def eval(self):
        return self

    def forward(self, input_ids, start_pos=0, past_key_values=None, **kwargs):
        logits = torch.full((1, input_ids.shape[-1], self.vocab_size), -20.0)
        target = self.script[min(self.step, len(self.script) - 1)]
        logits[0, -1, target] = 20.0
        self.step += 1
        return CausalLanguageModelOutput(logits=logits, past_key_values=None)


@unittest.skipUnless(os.path.exists(CHORD_PATH), 'chord.zip not found')
class TestChordTokenResolution(unittest.TestCase):
    def setUp(self):
        self.tokenizer = load_tokenizer()

    def test_session_resolves_angle_tokens(self):
        session = Session(self.tokenizer)
        self.assertEqual(session.token_name('cot_end'), '<|thought_end|>')
        self.assertEqual(session.token_id('cot_end'), self.tokenizer.token_to_id('<|thought_end|>'))
        self.assertEqual(session.token_id('cot_start'), self.tokenizer.token_to_id('<|thought_start|>'))
        self.assertEqual(session.token_id('im_end'), self.tokenizer.token_to_id('<|im_end|>'))
        self.assertEqual(session.token_id('tool_name_divider'),
                         self.tokenizer.token_to_id('<|tool_name_divider|>'))

    def test_both_spellings_and_aliases(self):
        session = Session(self.tokenizer)
        im_end = self.tokenizer.token_to_id('<|im_end|>')
        # Logical names, A1 form and A2 form all resolve to the same token
        for name in ['im_end', '[im_end]', '<|im_end|>']:
            self.assertEqual(session.token_id(name), im_end, name)
        thought_end = self.tokenizer.token_to_id('<|thought_end|>')
        for name in ['cot_end', '[cot_end]', '<|thought_end|>', 'thought_end']:
            self.assertEqual(session.token_id(name), thought_end, name)
        # Unknown names return None instead of raising
        self.assertIsNone(session.token_id('[unused_42]'))
        self.assertIsNone(session.token_id('nonexistent_token'))
        # A string that is neither a logical name nor an alias degrades to "a vocab token happens to have this text"
        self.assertEqual(session.token_id('the'), self.tokenizer.token_to_id('the'))

    def test_module_level_helpers(self):
        self.assertEqual(token_name_table(self.tokenizer)['cot_end'], '<|thought_end|>')
        self.assertEqual(resolve_token_name(self.tokenizer, '[im_end]'), '<|im_end|>')
        self.assertEqual(resolve_token_id(self.tokenizer, 'im_end'),
                         self.tokenizer.token_to_id('<|im_end|>'))
        self.assertEqual(resolve_token_id(self.tokenizer, '<|thought_end|>'),
                         self.tokenizer.token_to_id('<|thought_end|>'))

    def test_all_specials_resolved(self):
        session = Session(self.tokenizer)
        ids = session.special_ids()
        for name in SPEC_TOKENS:
            token_id = self.tokenizer.token_to_id(name)
            self.assertIsNotNone(token_id, name)
            self.assertIn(token_id, ids, name)

    def test_no_a1_tokens_in_chord(self):
        for name in ['[im_end]', '[cot_end]', '[pad]', '[unused_42]']:
            self.assertIsNone(self.tokenizer.token_to_id(name), name)


@unittest.skipUnless(os.path.exists(CHORD_PATH), 'chord.zip not found')
class TestChordForcedJSON(unittest.TestCase):
    def setUp(self):
        self.tokenizer = load_tokenizer()
        self.vocab = TokenVocab.from_tokenizer(self.tokenizer)

    def test_specials_banned_from_constrained_vocab(self):
        for name in SPEC_TOKENS:
            token_id = self.tokenizer.token_to_id(name)
            self.assertNotIn(token_id, self.vocab.texts, name)
        # The model vocab has 16384 entries, so most tokens should be available
        self.assertEqual(self.vocab.vocab_size, self.tokenizer.vocab_size)
        self.assertGreater(len(self.vocab.texts), 15000)

    def test_constraint_uses_angle_eos(self):
        eos_id = self.tokenizer.token_to_id('<|im_end|>')
        constraint = build_json_constraint(self.tokenizer, mode='object', eos_token_id=eos_id)
        self.assertEqual(constraint.eos_token_id, eos_id)
        constraint.commit_text('{"a": 1}')
        self.assertTrue(constraint.is_complete)
        token = int(Sampler(temperature=1.0, constraint=constraint)(
            torch.randn(1, self.tokenizer.vocab_size)).item())
        self.assertEqual(token, eos_id)

    def test_forced_json_walk_on_chord(self):
        '''Even with random logits the real chord vocab must produce legal JSON.'''
        eos_id = self.tokenizer.token_to_id('<|im_end|>')
        closers = [
            token_id for token_id, text in self.vocab.texts.items()
            if text in ('"', '}', ']')
        ]
        completed = 0
        for seed in range(3):
            torch.manual_seed(seed)
            constraint = build_json_constraint(self.tokenizer, mode='object', eos_token_id=eos_id)
            sampler = Sampler(temperature=1.0, constraint=constraint)
            pieces = []
            for _ in range(400):
                logits = torch.randn(1, self.tokenizer.vocab_size)
                logits[0, eos_id] = -1e9
                logits[0, closers] += 6.0
                token = int(sampler(logits).item())
                if token == eos_id:
                    break
                pieces.append(self.vocab.texts.get(token, ''))
            text = ''.join(pieces)
            if constraint.is_complete:
                completed += 1
                self.assertIsInstance(json.loads(text), dict)
        self.assertGreater(completed, 0)


@unittest.skipUnless(os.path.exists(CHORD_PATH), 'chord.zip not found')
class TestChordChatGating(unittest.TestCase):
    '''chat() under the chord vocab: free thinking, JSON enforced only after <|thought_end|>.'''

    def setUp(self):
        self.tokenizer = load_tokenizer()
        self.vocab_size = self.tokenizer.vocab_size
        # chord is a byte-level BPE: pick a real word token from the vocab as the "free generation" content
        self.word_id = self.tokenizer.token_to_id('the')
        self.word = self.tokenizer.decode([self.word_id], skip_special_tokens=True)

    def token(self, text):
        token_id = self.tokenizer.token_to_id(text)
        self.assertIsNotNone(token_id, text)
        return token_id

    def run_chat(self, script, max_new_tokens=32, response_format=None):
        model = _ScriptedModel(script, self.vocab_size)
        chunks = list(chat(
            model=model,
            tokenizer=self.tokenizer,
            device='cpu',
            messages=[{'role': 'user', 'content': 'hello'}],
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            response_format=response_format,
        ))
        content = ''.join(
            chunk.content for chunk in chunks if not chunk.is_cot and chunk.finish_reason is None
        )
        cot = ''.join(
            chunk.content for chunk in chunks if chunk.is_cot and chunk.finish_reason is None
        )
        return cot, content, chunks[-1].finish_reason

    def test_thought_end_triggers_constraint(self):
        '''The thinking block is free; the first token after <|thought_end|> must obey the JSON grammar.'''
        word, object_start = self.word_id, self.token('{')
        script = [
            word,                        # thinking block: free generation
            self.token('<|thought_end|>'),
            word,                        # answer block: illegal JSON, must be masked
            object_start,                # so JSON can only start here
        ]
        cot, content, finish = self.run_chat(script, max_new_tokens=8,
                                            response_format={'type': 'json_object'})
        self.assertEqual(cot.strip(), self.word.strip())    # the thinking block was unconstrained
        self.assertTrue(content.lstrip().startswith('{'), repr(content))
        self.assertIn(finish, ('stop', 'length'))

    def test_tool_tokens_do_not_leak_into_answer(self):
        '''Tool/divider tokens neither appear in JSON mode nor get emitted as text.'''
        word = self.word_id
        script = [
            word,
            self.token('<|thought_end|>'),
            self.token('<|tool_call_start|>'),      # not selectable under the constraint
            self.token('<|tool_name_divider|>'),    # not selectable under the constraint
            self.token('{'),
            self.token('"'),
            self.token('a'),
            self.token('"'),
            self.token(':'),
            self.token('1'),
            self.token('}'),
        ]
        _, content, finish = self.run_chat(script, max_new_tokens=24,
                                           response_format={'type': 'json_object'})
        self.assertNotIn('<|', content)
        self.assertNotIn('tool_call_start', content)
        self.assertTrue(content.lstrip().startswith('{'), repr(content))
        if finish == 'stop':
            self.assertEqual(json.loads(content), {'a': 1})

    def test_im_end_is_forced_only_when_complete(self):
        '''While the JSON is incomplete <|im_end|> is masked; once complete it is forced.'''
        word, im_end = self.word_id, self.token('<|im_end|>')
        script = [
            word,
            self.token('<|thought_end|>'),
            im_end,                # trying to stop at the start of the answer -> masked
            self.token('{'),
            self.token('}'),       # the {} object is complete
            im_end,                # now forced
        ]
        _, content, finish = self.run_chat(script, max_new_tokens=16,
                                           response_format={'type': 'json_object'})
        self.assertEqual(finish, 'stop')
        self.assertEqual(json.loads(content), {})

    def test_text_mode_is_unconstrained(self):
        '''Without response_format the answer block stays free (the JSON grammar does not block it).'''
        word = self.word_id
        script = [word, self.token('<|thought_end|>'), word, word]
        cot, content, _ = self.run_chat(script, max_new_tokens=5)
        self.assertEqual(cot.strip(), self.word.strip())
        self.assertEqual(content.strip(), (self.word * 2).strip())

    def test_thinking_disabled_starts_from_answer(self):
        '''With enable_thinking=False there is no thinking block, so the constraint applies from the first token.'''
        model = _ScriptedModel(
            [self.word_id, self.token('{'), self.token('}')], self.vocab_size
        )
        chunks = list(chat(
            model=model, tokenizer=self.tokenizer, device='cpu',
            messages=[{'role': 'user', 'content': 'hello'}],
            max_new_tokens=8, temperature=1.0, enable_thinking=False,
            response_format={'type': 'json_object'},
        ))
        content = ''.join(c.content for c in chunks if not c.is_cot and c.finish_reason is None)
        self.assertTrue(content.lstrip().startswith('{'), repr(content))
        self.assertEqual(chunks[-1].finish_reason, 'stop')
        self.assertEqual(json.loads(content), {})


if __name__ == '__main__':
    unittest.main(verbosity=2)
