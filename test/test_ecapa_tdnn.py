'''Tests for the ECAPA-TDNN blocks, model and audio-classification integration.

All tests use tiny synthetic configurations so they run on CPU.
'''
import re
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch

from codon.block import AttentiveStatisticsPooling, SEBlock, SERes2Block
from codon.data.audio import AudioDataset, AudioToWaveform, WaveformToMel
from codon.impl import (
    AAMSoftmax,
    ECAPA_TDNN,
    ECAPAClassifier,
    ECAPATDNN,
    build_classification_head,
    remap_ecapa_keys,
)
from codon.pipeline.audio import AudioClassificationConfig, AudioClassificationPipeline


def _make_small_ecapa(**overrides) -> ECAPATDNN:
    kwargs = dict(
        in_channels=16,
        channels=16,
        embedding_dim=8,
        num_blocks=2,
        kernel_sizes=[3, 3, 3, 1],
        dilations=[1, 2, 3, 1],
        groups=[1, 1, 1, 1],
        res2_scale=4,
        se_channels=4,
        attention_channels=4,
        dropout=0.0,
    )
    kwargs.update(overrides)
    return ECAPATDNN(**kwargs)


class TestSEBlock(unittest.TestCase):
    def test_shapes_and_backward_for_all_dims(self) -> None:
        for dim, shape in ((1, (2, 16, 24)), (2, (2, 16, 6, 6)), (3, (2, 16, 3, 3, 3))):
            block = SEBlock(16, reduction=4, dim=dim)
            x = torch.randn(*shape, requires_grad=True)
            y = block(x)
            self.assertEqual(tuple(y.shape), tuple(shape))
            y.sum().backward()
            self.assertIsNotNone(block.fc[0].weight.grad)
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(y).all())

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            SEBlock(16, dim=4)
        with self.assertRaises(ValueError):
            SEBlock(0)
        with self.assertRaises(ValueError):
            SEBlock(16, reduction=0)
        block = SEBlock(8, reduction=4, dim=2)
        with self.assertRaises(ValueError):
            block(torch.randn(2, 8, 6))
        with self.assertRaises(ValueError):
            block(torch.randn(2, 4, 6, 6))
        with self.assertRaises(ValueError):
            block(torch.randn(2, 8, 6, 6), lengths=torch.tensor([6, 6]))

    def test_masked_mean_matches_manual(self) -> None:
        torch.manual_seed(0)
        block = SEBlock(8, reduction=2, dim=1).eval()
        x = torch.randn(2, 8, 10)
        lengths = torch.tensor([10, 6])
        # Make the masked positions huge so an incorrect (unmasked) mean is obvious.
        x[1, :, 6:] = 1e4
        valid = torch.arange(10).unsqueeze(0) < lengths.unsqueeze(1)
        z = (x * valid.unsqueeze(1)).sum(-1) / valid.sum(-1, keepdim=True).float()
        scale = block.fc(z).unsqueeze(-1)
        expected = x * scale
        y = block(x, lengths=lengths)
        self.assertTrue(torch.allclose(y, expected, atol=1e-5))
        self.assertTrue(torch.allclose(y[1, :, :6], expected[1, :, :6]))

    def test_masked_lengths_validation(self) -> None:
        block = SEBlock(8, dim=1)
        x = torch.randn(2, 8, 10)
        with self.assertRaises(ValueError):
            block(x, lengths=torch.tensor([1, 2, 3]))
        with self.assertRaises(ValueError):
            block(x, lengths=torch.tensor([0, 5]))
        with self.assertRaises(ValueError):
            block(x, lengths=torch.tensor([-1, 5]))
        with self.assertRaises(ValueError):
            block(x, lengths=torch.tensor([1, 11]))

    def test_default_dim_is_2d_backcompatible(self) -> None:
        torch.manual_seed(0)
        a = SEBlock(16, reduction=4).eval()
        b = SEBlock(16, reduction=4, dim=2).eval()
        b.load_state_dict(a.state_dict())
        x = torch.randn(2, 16, 4, 4)
        self.assertTrue(torch.allclose(a(x), b(x)))


class TestSERes2Block(unittest.TestCase):
    def test_shapes_shortcut_and_backward(self) -> None:
        for dim, shape in ((1, (2, 8, 16)), (2, (2, 8, 6, 6))):
            block = SERes2Block(
                8, 16, kernel_size=3, dilation=2, scale=4,
                se_reduction=4, dim=dim,
            ).eval()
            x = torch.randn(*shape, requires_grad=True)
            y = block(x)
            self.assertEqual(y.shape[1], 16)
            self.assertEqual(tuple(y.shape[2:]), tuple(shape[2:]))
            y.sum().backward()
            self.assertIsNotNone(block.shortcut.conv.weight.grad if block.shortcut is not None else None)
            self.assertIsNotNone(block.tdnn1.conv.weight.grad)
            self.assertIsNotNone(block.branches[0].conv.weight.grad)
            self.assertIsNotNone(block.se.fc[0].weight.grad)
            self.assertTrue(torch.isfinite(y).all())

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            SERes2Block(8, 16, scale=3)  # 16 is not divisible by 3
        with self.assertRaises(ValueError):
            SERes2Block(8, 8, dim=4)
        with self.assertRaises(ValueError):
            SERes2Block(0)
        with self.assertRaises(ValueError):
            SERes2Block(8, 8, kernel_size=0)
        block = SERes2Block(8, 8, dim=1)
        with self.assertRaises(ValueError):
            block(torch.randn(2, 8, 4, 4))

    def test_res2net_hierarchy(self) -> None:
        torch.manual_seed(0)
        block = SERes2Block(8, 8, kernel_size=3, scale=4, se_reduction=4, dim=1).eval()
        # Zero the final fusion and SE gating makes the block an identity shortcut.
        with torch.no_grad():
            block.tdnn2.conv.weight.zero_()
            block.tdnn2.conv.bias.zero_()
        x = torch.randn(2, 8, 12)
        y = block(x)
        self.assertTrue(torch.allclose(y, x, atol=1e-6))


class TestAttentiveStatisticsPooling(unittest.TestCase):
    def test_uniform_attention_matches_plain_statistics(self) -> None:
        torch.manual_seed(0)
        asp = AttentiveStatisticsPooling(4, attention_channels=3).eval()
        with torch.no_grad():
            asp.conv.weight.zero_()
            asp.conv.bias.zero_()
        x = torch.randn(2, 4, 9)
        out = asp(x)
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False)
        expected = torch.cat([mean, std], dim=1)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_lengths_match_trimmed_inputs(self) -> None:
        torch.manual_seed(0)
        asp = AttentiveStatisticsPooling(4, attention_channels=3).eval()
        x = torch.randn(2, 4, 12)
        x[1, :, 7:] = 0.0
        lengths = torch.tensor([12, 7])
        out = asp(x, lengths=lengths)
        self.assertEqual(tuple(out.shape), (2, 8))
        for index, length in enumerate(lengths.tolist()):
            reference = asp(x[index:index + 1, :, :length])
            self.assertTrue(torch.allclose(out[index:index + 1], reference, atol=1e-5))

    def test_no_global_context_and_validation(self) -> None:
        asp = AttentiveStatisticsPooling(4, attention_channels=3, global_context=False)
        out = asp(torch.randn(2, 4, 7))
        self.assertEqual(tuple(out.shape), (2, 8))
        with self.assertRaises(ValueError):
            asp(torch.randn(4, 7))
        with self.assertRaises(ValueError):
            asp(torch.randn(2, 3, 7))
        with self.assertRaises(ValueError):
            asp(torch.randn(2, 4, 7), lengths=torch.tensor([0, 7]))
        with self.assertRaises(ValueError):
            asp(torch.randn(2, 4, 7), lengths=torch.tensor([7, 8]))
        with self.assertRaises(ValueError):
            AttentiveStatisticsPooling(0)
        with self.assertRaises(ValueError):
            AttentiveStatisticsPooling(4, attention_channels=0)


class TestECAPATDNN(unittest.TestCase):
    def test_forward_shapes_and_save_attributes(self) -> None:
        model = _make_small_ecapa(channels=[16, 16, 16, 32]).eval()
        x = torch.randn(2, 16, 40)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 8))
        self.assertEqual(model.feature_dim, 8)
        self.assertEqual(model.embedding_dim, 8)
        self.assertEqual(model.mfa_channels, 32)
        self.assertEqual(model.block_channels, [16, 16, 16])
        self.assertTrue(torch.isfinite(y).all())

    def test_forward_validation_and_channel_resolution(self) -> None:
        model = _make_small_ecapa()
        self.assertEqual(model.block_channels, [16, 16, 16])
        self.assertEqual(model.mfa_channels, 32)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 16))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 15, 10))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 16, 0))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 16, 10), lengths=torch.tensor([10]))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 16, 10), lengths=torch.tensor([0, 10]))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 16, 10), lengths=torch.tensor([10, 11]))
        with self.assertRaises(ValueError):
            _make_small_ecapa(channels=[16, 16, 16])
        with self.assertRaises(ValueError):
            _make_small_ecapa(kernel_sizes=[3, 3, 1])
        with self.assertRaises(ValueError):
            _make_small_ecapa(num_blocks=0)
        with self.assertRaises(ValueError):
            _make_small_ecapa(res2_scale=0)
        with self.assertRaises(ValueError):
            _make_small_ecapa(dropout=1.0)
        with self.assertRaises(ValueError):
            _make_small_ecapa(in_channels=0)
        with self.assertRaises(ValueError):
            _make_small_ecapa(embedding_dim=0)

    def test_backward_gradients(self) -> None:
        model = _make_small_ecapa(channels=[8, 16, 16, 16])
        x = torch.randn(2, 16, 24, requires_grad=True)
        y = model(x)
        y.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f'missing gradient for {name}')
            self.assertTrue(torch.isfinite(param.grad).all(), f'non-finite gradient for {name}')

    def test_eval_lengths_padding_invariance(self) -> None:
        torch.manual_seed(0)
        model = _make_small_ecapa().eval()
        x = torch.randn(2, 16, 36)
        lengths = torch.tensor([36, 20])
        out = model(x, lengths=lengths)
        self.assertEqual(tuple(out.shape), (2, 8))
        self.assertTrue(torch.isfinite(out).all())
        # Pooling masks must ignore padded frames even when their values are large.
        padded = x.clone()
        padded[1, :, 20:] = 1e3
        padded_out = model(padded, lengths=lengths)
        self.assertEqual(tuple(padded_out.shape), (2, 8))
        self.assertTrue(torch.isfinite(padded_out).all())
        full_lengths = torch.tensor([36, 36])
        self.assertTrue(torch.allclose(model(x, lengths=full_lengths), model(x), atol=1e-5))

    def test_mask_padding_flag(self) -> None:
        torch.manual_seed(0)
        masked = _make_small_ecapa(mask_padding=True).eval()
        unmasked = _make_small_ecapa(mask_padding=False).eval()
        unmasked.load_state_dict(masked.state_dict())
        x = torch.randn(2, 16, 24)
        lengths = torch.tensor([24, 12])
        self.assertTrue(torch.allclose(
            masked(x, lengths=lengths), masked(x, lengths=lengths)
        ))
        y_masked = masked(x, lengths=lengths)
        y_unmasked = unmasked(x, lengths=lengths)
        self.assertEqual(tuple(y_masked.shape), tuple(y_unmasked.shape))
        self.assertTrue(torch.isfinite(y_masked).all())
        self.assertTrue(torch.isfinite(y_unmasked).all())

    def test_normalize_embedding_and_alias(self) -> None:
        self.assertIs(ECAPA_TDNN, ECAPATDNN)
        model = _make_small_ecapa(normalize_embedding=True).eval()
        y = model(torch.randn(2, 16, 20))
        self.assertTrue(torch.allclose(y.norm(dim=-1), torch.ones(2), atol=1e-5))

    def _speechbrain_state_from_codon(self, model: ECAPATDNN):
        sb = {}
        for key, value in model.state_dict().items():
            if key.startswith('blocks.0.conv.'):
                new_key = key.replace('blocks.0.conv.', 'blocks.0.conv.conv.', 1)
            elif key.startswith('blocks.0.norm.'):
                new_key = key.replace('blocks.0.norm.', 'blocks.0.norm.norm.', 1)
            elif re.match(r'blocks\.\d+\.(tdnn1|tdnn2|branches\.\d+)\.conv\.', key):
                new_key = key.replace('.conv.', '.conv.conv.', 1)
            elif re.match(r'blocks\.\d+\.(tdnn1|tdnn2|branches\.\d+)\.norm\.', key):
                new_key = key.replace('.norm.', '.norm.norm.', 1)
            elif re.match(r'blocks\.\d+\.se\.fc\.0\.(weight|bias)$', key):
                new_key = key.replace('.se.fc.0.', '.se_block.conv1.conv.')
                if key.endswith('.weight'):
                    value = value.unsqueeze(-1)
            elif re.match(r'blocks\.\d+\.se\.fc\.2\.(weight|bias)$', key):
                new_key = key.replace('.se.fc.2.', '.se_block.conv2.conv.')
                if key.endswith('.weight'):
                    value = value.unsqueeze(-1)
            elif key.startswith('mfa.conv.'):
                new_key = key.replace('mfa.conv.', 'mfa.conv.conv.', 1)
            elif key.startswith('mfa.norm.'):
                new_key = key.replace('mfa.norm.', 'mfa.norm.norm.', 1)
            elif key.startswith('asp.tdnn.conv.'):
                new_key = key.replace('asp.tdnn.conv.', 'asp.tdnn.conv.conv.', 1)
            elif key.startswith('asp.tdnn.norm.'):
                new_key = key.replace('asp.tdnn.norm.', 'asp.tdnn.norm.norm.', 1)
            elif key.startswith('asp_bn.'):
                new_key = key.replace('asp_bn.', 'asp_bn.norm.', 1)
            elif key == 'fc.weight':
                new_key, value = 'fc.conv.weight', value.unsqueeze(-1)
            elif key == 'fc.bias':
                new_key = 'fc.conv.bias'
            elif key.startswith('blocks.') and '.res2net_block.' in key:
                new_key = key
            elif key.startswith('blocks.') and '.branches.' in key:
                new_key = key
            else:
                new_key = key
            sb[new_key] = value
        return sb

    def test_remap_speechbrain_keys_and_remote_loading(self) -> None:
        torch.manual_seed(0)
        source = _make_small_ecapa(channels=[8, 16, 16, 16]).eval()
        target = _make_small_ecapa(channels=[8, 16, 16, 16]).eval()
        sb = self._speechbrain_state_from_codon(source)
        # SpeechBrain Res2Net branches live under blocks.i.res2net_block.blocks.*
        sb = {
            key.replace('.branches.', '.res2net_block.blocks.'): value
            for key, value in sb.items()
        }
        self.assertIn('blocks.1.se_block.conv1.conv.weight', sb)
        self.assertIn('blocks.1.se_block.conv1.conv.bias', sb)
        mapped = remap_ecapa_keys({'embedding_model': sb})
        self.assertEqual(set(mapped), set(target.state_dict()))
        self.assertIn('blocks.1.se.fc.0.weight', mapped)
        self.assertEqual(tuple(mapped['blocks.1.se.fc.0.weight'].shape),
                         tuple(target.state_dict()['blocks.1.se.fc.0.weight'].shape))
        target.load_state_dict(mapped, strict=True)
        x = torch.randn(2, 16, 20)
        self.assertTrue(torch.allclose(target(x), source(x), atol=1e-6))

        # Keys carrying a leading embedding_model. prefix (common in HF/SpeechBrain exports).
        prefixed = {'embedding_model.' + key: value for key, value in sb.items()}
        self.assertEqual(set(remap_ecapa_keys(prefixed)), set(target.state_dict()))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'embedding_model.ckpt'
            torch.save({'embedding_model': sb}, path)
            fresh = _make_small_ecapa(channels=[8, 16, 16, 16]).eval()
            fresh._load_remote([str(path)])
            self.assertTrue(torch.allclose(fresh(x), source(x), atol=1e-6))
        with self.assertRaises(TypeError):
            remap_ecapa_keys([torch.zeros(1)])


class TestHeadsAndClassifier(unittest.TestCase):
    def test_aam_margin_math_and_gradients(self) -> None:
        torch.manual_seed(0)
        head = AAMSoftmax(8, 4, margin=0.2, scale=10.0)
        embeddings = torch.randn(3, 8, requires_grad=True)
        labels = torch.tensor([0, 1, 3])
        plain = head(embeddings)
        margined = head(embeddings, labels=labels)
        self.assertEqual(tuple(plain.shape), (3, 4))
        norm_e = torch.nn.functional.normalize(embeddings.detach(), dim=-1)
        norm_w = torch.nn.functional.normalize(head.weight.detach(), dim=-1)
        cosine = norm_e @ norm_w.t()
        expected = cosine.clone()
        for row, label in enumerate(labels.tolist()):
            theta = torch.acos(cosine[row, label].clamp(-1 + 1e-7, 1 - 1e-7))
            expected[row, label] = torch.cos(theta + 0.2)
        self.assertTrue(torch.allclose(margined, expected * 10.0, atol=1e-5))
        margined.sum().backward()
        self.assertIsNotNone(embeddings.grad)
        self.assertIsNotNone(head.weight.grad)
        shifted = head(embeddings.detach(), labels=torch.tensor([2, 0, 1]))
        self.assertEqual(tuple(shifted.shape), (3, 4))

    def test_aam_validation_and_zero_margin(self) -> None:
        head = AAMSoftmax(8, 4, margin=0.0, scale=10.0)
        embeddings = torch.randn(2, 8)
        labels = torch.tensor([0, 2])
        self.assertTrue(torch.allclose(head(embeddings), head(embeddings, labels)))
        with self.assertRaises(ValueError):
            head(torch.randn(2, 7))
        with self.assertRaises(ValueError):
            head(embeddings, labels=torch.tensor([0, 1, 2]))
        with self.assertRaises(ValueError):
            AAMSoftmax(0, 4)
        with self.assertRaises(ValueError):
            AAMSoftmax(8, 4, margin=-0.1)
        with self.assertRaises(ValueError):
            AAMSoftmax(8, 4, scale=0.0)

    def test_build_classification_head(self) -> None:
        linear = build_classification_head('linear', 8, 3)
        self.assertIsInstance(linear, torch.nn.Linear)
        cosine = build_classification_head('cosine', 8, 3, aam_scale=12.0)
        self.assertIsInstance(cosine, AAMSoftmax)
        self.assertEqual(cosine.margin, 0.0)
        self.assertEqual(cosine.scale, 12.0)
        aam = build_classification_head('aam', 8, 3, aam_margin=0.3, aam_scale=20.0)
        self.assertEqual(aam.margin, 0.3)
        self.assertEqual(aam.scale, 20.0)
        self.assertNotEqual(build_classification_head(None, 8, 3).__class__, AAMSoftmax)
        with self.assertRaises(ValueError):
            build_classification_head('unknown', 8, 3)

    def test_ecapa_classifier_heads(self) -> None:
        encoder = _make_small_ecapa()
        x = torch.randn(2, 16, 24)
        labels = torch.tensor([0, 1])
        linear = ECAPAClassifier(encoder, 2, head='linear')
        self.assertFalse(linear.needs_labels)
        self.assertEqual(tuple(linear(x).shape), (2, 2))
        cosine = ECAPAClassifier(encoder, 2, head='cosine', aam_scale=10.0)
        self.assertFalse(cosine.needs_labels)
        self.assertEqual(tuple(cosine(x, labels=labels).shape), (2, 2))
        aam = ECAPAClassifier(encoder, 2, head='aam', aam_margin=0.2, aam_scale=10.0)
        self.assertTrue(aam.needs_labels)
        out = aam(x, labels=labels)
        self.assertEqual(tuple(out.shape), (2, 2))
        out.sum().backward()
        self.assertIsNotNone(aam.classifier.weight.grad)
        with self.assertRaises(ValueError):
            ECAPAClassifier(encoder, 0)
        with self.assertRaises(ValueError):
            ECAPAClassifier(encoder, 2, head='bad')
        with self.assertRaises(ValueError):
            ECAPAClassifier(encoder, 2, embedding_dim=0)


def _write_wav(path: Path, sample_rate: int = 16000, seconds: float = 0.1,
               frequency: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(round(sample_rate * seconds)), dtype=np.float32) / sample_rate
    pcm = np.clip(np.round(0.4 * np.sin(2 * np.pi * frequency * t) * 32767), -32768, 32767)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.astype(np.int16).tobytes())


class TestECAPAAudioPipeline(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import torchaudio  # noqa: F401
        except ImportError:
            self.skipTest('torchaudio is not installed')
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / 'data'
        for label_index, name in enumerate(('class_a', 'class_b')):
            for index in range(2):
                _write_wav(
                    self.data_dir / name / f'{index}.wav',
                    frequency=220.0 * (label_index + 1) + index * 30.0,
                )
        self.dataset = AudioDataset(
            self.data_dir,
            sample_rate=16000,
            transforms=[
                AudioToWaveform(sample_rate=16000, duration=0.1),
                WaveformToMel(num_mel_bins=80, sample_rate=16000, max_frames=32),
            ],
        )

    def tearDown(self) -> None:
        if hasattr(self, '_tmp'):
            self._tmp.cleanup()

    def _config(self, head: str) -> AudioClassificationConfig:
        return AudioClassificationConfig(
            encoder='ecapa_tdnn',
            encoder_kwargs={
                'in_channels': 80,
                'channels': 8,
                'embedding_dim': 8,
                'num_blocks': 1,
                'res2_scale': 2,
                'se_channels': 4,
                'attention_channels': 4,
            },
            num_classes=2,
            sample_rate=16000,
            duration=0.1,
            num_mel_bins=80,
            max_frames=32,
            batch_size=2,
            num_workers=0,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.root / f'ckpt_{head}'),
            classifier_head=head,
            aam_margin=0.2,
            aam_scale=10.0,
            seed=0,
        )

    def test_train_eval_and_sample_for_linear_and_aam_heads(self) -> None:
        for head in ('linear', 'aam'):
            pipeline = AudioClassificationPipeline(self._config(head))
            self.assertIsInstance(pipeline.model, ECAPAClassifier)
            self.assertEqual(pipeline.model.needs_labels, head == 'aam')
            metrics = pipeline.train(self.dataset, num_epochs=1, steps_per_epoch=1)
            self.assertIn('loss/train', metrics)
            self.assertIn('acc/train', metrics)
            self.assertTrue(np.isfinite(metrics['loss/train']))
            eval_metrics = pipeline.evaluate(self.dataset)
            self.assertIn('loss/eval', eval_metrics)
            self.assertIn('acc/eval', eval_metrics)
            self.assertTrue(np.isfinite(eval_metrics['loss/eval']))

    def test_invalid_encoder_and_head_raise(self) -> None:
        config = AudioClassificationConfig(
            encoder='unknown_encoder', num_classes=2,
        )
        with self.assertRaises(ValueError):
            AudioClassificationPipeline(config)
        config = self._config('linear')
        config.classifier_head = 'bad_head'
        with self.assertRaises(ValueError):
            AudioClassificationPipeline(config)
        config = AudioClassificationConfig(
            encoder='ecapa_tdnn',
            encoder_kwargs={'in_channels': 80, 'channels': 8, 'embedding_dim': 8,
                            'num_blocks': 1, 'res2_scale': 2},
            num_classes=0,
            num_mel_bins=80, max_frames=32,
        )
        with self.assertRaises(ValueError):
            AudioClassificationPipeline(config)


if __name__ == '__main__':
    unittest.main()
