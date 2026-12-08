'''
Adapter tests between MotifChord and codon.pipeline.pretrain / codon.pipeline.sft.

Reuses the fake-tower MotifChord from test_chord_forward.py (the real model pulls remote weights in __init__):

    pretrain: `PretrainConfig.batch_builder` -> (model_kwargs, labels),
               the training loop's `self.model(**model_kwargs)` passes modality fields through;
    sft:      `SFTPipeline.train_step` picks batch fields from the forward signature
              (images / *_patch_indices / attention_mask -> mask); pure-text models are unaffected.
'''

import math
import os
import shutil
import sys
import unittest
import uuid
from unittest import mock

import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'test'))

from test_chord_forward import (          # noqa: E402  (reuse the test fixtures)
    VISION_TOKENS,
    build_model,
    build_tokenizer,
)

from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput
from codon.pipeline.base import move_to_device, select_model_kwargs
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline
from codon.pipeline.sft import SFTConfig, SFTPipeline, SFTStage, build_sft_stages


def _tmpdir(testcase, prefix: str) -> str:
    '''
     A temporary directory inside the workspace plus automatic cleanup.

     Two pitfalls: directories created by `tempfile.mkdtemp` are refused for writes in this restricted sandbox (ACL),
     and the system temp directory is not inside the writable area, so this uses `os.makedirs` plus a unique suffix.
    '''
    path = os.path.join(project_root, f'{prefix}{uuid.uuid4().hex[:8]}')
    os.makedirs(path, exist_ok=True)
    testcase.addCleanup(shutil.rmtree, path, True)
    return path


def _setup_quiet(pipe):
    '''
     `pipeline.setup()` registers an atexit callback that saves a checkpoint when the process exits.

     The tests mask it out: nothing writes `last.pt` at exit and the file sandbox never blocks.
    '''
    from codon.utils.lifecycle import exit_manager

    with mock.patch.object(
        exit_manager, 'register', lambda *args, **kwargs: args[0] if args else None
    ):
        pipe.setup()
    return pipe


class _TextOnlyLM(CausalLanguageModel):
    '''A pure-text model that declares no modality capability and whose forward takes no modality fields.'''

    def __init__(self, vocab_size: int, model_dim: int = 16):
        super().__init__()
        self.token_emb = torch.nn.Embedding(vocab_size, model_dim)
        self.proj_out = torch.nn.Linear(model_dim, vocab_size, bias=False)

    def forward(self, input_ids, start_pos=0, past_key_values=None, output_attentions=False):
        return CausalLanguageModelOutput(logits=self.proj_out(self.token_emb(input_ids)))


def _counting_vision(model):
    '''Wrap the fake vision tower in a counter to assert that modalities really are encoded.'''
    vision = model.vision
    counter = {'n': 0}

    class _Counting(torch.nn.Module):
        def forward(self, x):
            counter['n'] += 1
            return vision(x)

    model.vision = _Counting()
    return counter


def _make_batch(vocab_size: int, batch_size: int = 2, seq_len: int = 12):
    '''Build a "text + image placeholder" batch (labels are -100 at the placeholders).

    images uses the nested form (one image per batch row); a flat list means "every row carries these images".
    '''
    input_ids = torch.randint(8, vocab_size, (batch_size, seq_len))
    labels = input_ids.clone()
    for b in range(batch_size):
        input_ids[b, 2:2 + VISION_TOKENS] = 0
        labels[b, 2:2 + VISION_TOKENS] = -100
    return {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': torch.ones(batch_size, seq_len, dtype=torch.long),
        'images': [[torch.randn(3, 32, 32)] for _ in range(batch_size)],
        'image_patch_indices': torch.stack([
            torch.arange(2, 2 + VISION_TOKENS) for _ in range(batch_size)
        ]),
    }


class TestModelKwargsSelection(unittest.TestCase):
    '''pipeline.base: pick fields from the forward signature'''

    def test_text_model_gets_only_supported_keys(self):
        model = _TextOnlyLM(32)
        picked = select_model_kwargs(model, _make_batch(32, batch_size=1))

        self.assertEqual(set(picked), {'input_ids'})    # takes no mask/images, so no TypeError

    def test_multimodal_model_gets_aliased_mask(self):
        model = build_model()
        batch = _make_batch(model.config.vocab_size, batch_size=2)

        picked = select_model_kwargs(model, batch)

        self.assertEqual(
            set(picked), {'input_ids', 'mask', 'images', 'image_patch_indices'}
        )
        self.assertIs(picked['mask'], batch['attention_mask'])   # attention_mask -> mask

    def test_move_to_device_keeps_nesting(self):
        nested = [[torch.zeros(2), torch.ones(2)], [torch.full((2,), 2.0)]]
        moved = move_to_device(nested, torch.device('cpu'))

        self.assertIsInstance(moved, list)
        self.assertIsInstance(moved[0], list)
        self.assertEqual(len(moved[0]), 2)
        self.assertEqual(len(moved[1]), 1)


class TestPretrainMultimodal(unittest.TestCase):
    '''pipeline.pretrain: batch_builder passes modalities through'''

    def setUp(self):
        self.tokenizer = build_tokenizer()
        self.model = build_model(vocab_size=self.tokenizer.vocab_size)
        self.counter = _counting_vision(self.model)
        self.tmpdir = _tmpdir(self, 'chord_pretrain_')

    def _pipeline(self, builder):
        config = PretrainConfig(
            compiled=False,
            use_progress=False,
            save_every_steps=0,
            sanity_every_steps=0,
            ckpt_dir=self.tmpdir,
            base_context=64,
            target_context=64,
            global_batch_tokens=64 * 2,
            step_mode='min',
            batch_builder=builder,
        )
        pipe = PretrainPipeline(self.model, tokenizer=self.tokenizer, config=config)
        return _setup_quiet(pipe)

    def test_pretrain_step_drives_modality(self):
        data = _make_batch(self.tokenizer.vocab_size, batch_size=2)
        images, indices = data['images'], data['image_patch_indices']
        batch = (torch.randn(0), data['input_ids'], data['labels'])   # (stage, inputs, labels)

        def builder(b):
            return (
                {'input_ids': b[1], 'images': images, 'image_patch_indices': indices},
                b[2],
            )

        metrics = self._pipeline(builder).train_step(batch)

        # One image per batch row -> the vision tower runs twice (modalities really encoded and injected)
        self.assertEqual(self.counter['n'], 2)
        self.assertTrue(math.isfinite(metrics['loss/train']))
        self.assertGreaterEqual(metrics['loss/train'], 0.0)
        self.assertIsNotNone(self.model.token_emb.weight.grad)

    def test_pretrain_supports_image_patch_id(self):
        '''With only image_patch_id given, forward scans the placeholders itself (as training pipelines often do).'''
        data = _make_batch(self.tokenizer.vocab_size, batch_size=2)
        images = data['images']
        batch = (torch.randn(0), data['input_ids'], data['labels'])

        def builder(b):
            return (
                {'input_ids': b[1], 'images': images, 'image_patch_id': 0},
                b[2],
            )

        metrics = self._pipeline(builder).train_step(batch)

        self.assertEqual(self.counter['n'], 2)          # one image per row
        self.assertEqual(metrics['loss/train'], metrics['loss/train'])   # not NaN

    def test_pretrain_text_only_still_works(self):
        '''The default batch_builder (pure text (stage, inputs, labels)) is unaffected.'''
        input_ids = torch.randint(8, self.tokenizer.vocab_size, (2, 12))

        pipe = self._pipeline(None)
        metrics = pipe.train_step((torch.randn(0), input_ids, input_ids.clone()))

        self.assertEqual(self.counter['n'], 0)
        self.assertTrue(math.isfinite(metrics['loss/train']))


class _StubStageDataset:
    '''A minimal SFT stage whose __getitem__ returns a pre-batched dict.'''

    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self.batch


class TestSFTMultimodal(unittest.TestCase):
    '''pipeline.sft: modality fields and dataset placeholder parameters pass through'''

    def setUp(self):
        self.tokenizer = build_tokenizer()
        self.model = build_model(vocab_size=self.tokenizer.vocab_size)
        self.counter = _counting_vision(self.model)
        self.tmpdir = _tmpdir(self, 'chord_sft_')

    def _pipeline(self, batch):
        config = SFTConfig(
            compiled=False, use_progress=False, save_every_steps=0,
            probe_every_steps=0, ckpt_dir=self.tmpdir,
        )
        stage = SFTStage(name='stage0', dataset=_StubStageDataset(batch), epochs=1)
        pipe = SFTPipeline(self.model, tokenizer=self.tokenizer, stages=[stage], config=config)
        return _setup_quiet(pipe)

    def test_sft_step_drives_modality(self):
        batch = _make_batch(self.tokenizer.vocab_size, batch_size=2)

        metrics = self._pipeline(batch).train_step(batch)

        self.assertEqual(self.counter['n'], 2)          # one image per row
        self.assertTrue(math.isfinite(metrics['loss/train']))
        self.assertGreaterEqual(metrics['loss/train'], 0.0)
        self.assertIsNotNone(self.model.token_emb.weight.grad)

    def test_sft_text_only_batch_unchanged(self):
        input_ids = torch.randint(8, self.tokenizer.vocab_size, (2, 12))
        batch = {
            'input_ids': input_ids,
            'labels': input_ids.clone(),
            'attention_mask': torch.ones(2, 12, dtype=torch.long),
        }

        metrics = self._pipeline(batch).train_step(batch)

        self.assertEqual(self.counter['n'], 0)
        self.assertTrue(math.isfinite(metrics['loss/train']))

    def test_pad_positions_do_not_affect_earlier_logits(self):
        '''Right padding + labels=-100: changing tokens in the padding region must not affect earlier logits.

        (GDN state only propagates forward and GQA's padding keys are masked by attention_mask,
        so right padding is safe for the training signal of the real tokens in the batch.)
        '''
        data = _make_batch(self.tokenizer.vocab_size, batch_size=1, seq_len=16)
        data['input_ids'][0, 10:] = 7
        data['attention_mask'][0, 10:] = 0
        data['labels'][0, 10:] = -100

        perturbed = {k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in data.items()}
        perturbed['input_ids'][0, 11:] = 9

        with torch.no_grad():
            first = self.model(**select_model_kwargs(self.model, data)).logits
            second = self.model(**select_model_kwargs(self.model, perturbed)).logits

        self.assertTrue(torch.allclose(first[:, :10], second[:, :10], atol=1e-6))
        self.assertEqual(self.counter['n'], 2)          # both steps injected the modality

    def test_build_sft_stages_injects_model_patch_size(self):
        '''build_sft_stages passes patch_size down to the dataset -> Session.'''
        folder = _tmpdir(self, 'chord_sft_data_')
        with open(os.path.join(folder, 'rows.jsonl'), 'w', encoding='utf-8') as f:
            f.write('{"input": "hello", "content": "world"}\n')

        captured = {}

        import codon.data.sft as sft_data
        real_session = sft_data.Session

        def spy_session(*args, **kwargs):
            captured.update(kwargs)
            return real_session(*args, **kwargs)

        sft_data.Session = spy_session
        try:
            stages = build_sft_stages(
                [{'name': 's0', 'folder': folder}],
                self.tokenizer, pad_length=32, batch_size=1,
                patch_size=16, audio_pool_stride=8,
            )
            dataset = stages[0].dataset
            dataset._build_sample(dataset.groups[0])
        finally:
            sft_data.Session = real_session

        self.assertEqual(dataset.patch_size, 16)
        self.assertEqual(captured.get('patch_size'), 16)
        self.assertEqual(captured.get('audio_pool_stride'), 8)

    def test_custom_dataset_without_patch_size_still_builds(self):
        '''A custom dataset without these parameters gets nothing injected, so no TypeError.'''

        class _Tiny:
            def __init__(self, folder, tokenizer, pad_length, batch_size):
                self.args = (folder, pad_length, batch_size)

            def __len__(self):
                return 1

        folder = _tmpdir(self, 'chord_sft_custom_')
        stages = build_sft_stages(
            [{'name': 's0', 'folder': folder}],
            self.tokenizer, pad_length=32, batch_size=1,
            dataset_cls=_Tiny, patch_size=16, audio_pool_stride=8,
        )

        self.assertEqual(stages[0].dataset.args, (folder, 32, 1))


if __name__ == '__main__':
    unittest.main(verbosity=2)
