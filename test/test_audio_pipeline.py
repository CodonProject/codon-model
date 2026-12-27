'''Tests for the audio data utilities and the audio training pipelines.

All models are tiny synthetic configurations and the datasets are temporary
class-folder wav files, so the whole file runs in CPU-only environments.
'''
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch

from codon.data.audio import (
    AudioDataset,
    AudioItem,
    AudioToWaveform,
    WaveformToMel,
    collate_audio_items,
    load_audio,
)
from codon.pipeline.audio import (
    AudioAutoencoderConfig,
    AudioAutoencoderPipeline,
    AudioClassificationConfig,
    AudioClassificationPipeline,
    AudioDiffusionConfig,
    AudioDiffusionPipeline,
    AudioConfig,
)
from codon.pipeline.audio.classification import WhisperAudioClassifier


def write_wav(path: Path, sample_rate: int = 16000, seconds: float = 0.1,
              frequency: float = 440.0, channels: int = 1) -> None:
    '''Write a sine-wave PCM16 wav file.'''
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(round(sample_rate * seconds)), dtype=np.float32) / sample_rate
    tone = (0.4 * np.sin(2.0 * np.pi * frequency * t)).astype(np.float32)
    if channels > 1:
        data = np.stack([tone] * channels, axis=1)
    else:
        data = tone[:, None]
    pcm = np.clip(np.round(data * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


class AudioTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / 'data'
        self.ckpt_dir = self.root / 'ckpt'
        for label_index, label_name in enumerate(('class_a', 'class_b')):
            for item_index in range(2):
                write_wav(
                    self.data_dir / label_name / f'{item_index}.wav',
                    sample_rate=16000,
                    seconds=0.1,
                    frequency=220.0 * (label_index + 1) + item_index * 30.0,
                )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_dataset(self, duration: float = 0.1) -> AudioDataset:
        return AudioDataset(
            self.data_dir,
            sample_rate=16000,
            transforms=AudioToWaveform(sample_rate=16000, duration=duration),
        )


class TestAudioData(AudioTestBase):
    def test_waveform_transform_padding_crop_and_clamp(self) -> None:
        transform = AudioToWaveform(sample_rate=16000, duration=0.1)
        short = transform(torch.ones(1, 100))
        self.assertEqual(short.shape, (1, 1600))
        self.assertTrue(torch.all(short[:, 100:] == 0))

        long = (torch.arange(2000, dtype=torch.float32) / 100.0).view(1, -1)
        cropped = transform(long)
        self.assertEqual(cropped.shape, (1, 1600))
        self.assertTrue(torch.all(cropped <= 1.0))
        self.assertTrue(torch.allclose(cropped, long[:, :1600].clamp(-1, 1)))

        stereo = transform(torch.stack([torch.zeros(160), torch.ones(160)]))
        self.assertEqual(stereo.shape, (1, 1600))

    def test_waveform_to_mel_shapes_and_padding(self) -> None:
        try:
            import torchaudio  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest('torchaudio is not installed')
        to_mel = WaveformToMel(num_mel_bins=80, sample_rate=16000, max_frames=64)
        short = to_mel(torch.randn(1, 1600))
        self.assertEqual(short.shape, (80, 64))
        self.assertTrue(torch.isfinite(short).all())
        long = to_mel(torch.randn(1, 16000 * 2))
        self.assertEqual(long.shape, (80, 64))
        self.assertEqual(float(to_mel(torch.zeros(1, 1600))[:, 32:].max()), -10.0)
        with self.assertRaises(ValueError):
            WaveformToMel(num_mel_bins=0)

    def test_audio_item_and_collate(self) -> None:
        items = [
            AudioItem(audio=torch.zeros(1, 8), label=0, path='a.wav'),
            AudioItem(audio=torch.ones(1, 8), label=1, path='b.wav'),
        ]
        batch = collate_audio_items(items)
        self.assertEqual(batch.audio.shape, (2, 1, 8))
        self.assertEqual(batch.label.tolist(), [0, 1])
        self.assertEqual(batch.path, ['a.wav', 'b.wav'])

        unlabeled = collate_audio_items([AudioItem(audio=torch.zeros(1, 8))])
        self.assertIsNone(unlabeled.label)
        self.assertIsNone(unlabeled.path)

    def test_dataset_class_folders_split_and_summary(self) -> None:
        dataset = AudioDataset(
            self.data_dir,
            sample_rate=16000,
            transforms=AudioToWaveform(sample_rate=16000, duration=0.05),
            return_path=True,
        )
        self.assertEqual(len(dataset), 4)
        self.assertEqual(dataset.classes, ['class_a', 'class_b'])
        item = dataset[0]
        self.assertIsInstance(item, AudioItem)
        self.assertEqual(item.audio.shape, (1, 800))
        self.assertIn(item.label, (0, 1))
        self.assertTrue(item.path.endswith('.wav'))
        first = dataset.split(rank=0, world_size=2)
        second = dataset.split(rank=1, world_size=2)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 2)
        with self.assertRaises(ValueError):
            dataset.split(rank=2, world_size=2)
        self.assertIn('samples=4', dataset.summary())
        self.assertIn('classes=2', dataset.summary())

    def test_dataset_manifest_and_load_audio(self) -> None:
        import json
        manifest = self.root / 'manifest.jsonl'
        rows = []
        for label_name in ('class_a', 'class_b'):
            for item_index in range(2):
                rows.append({
                    'audio': str(self.data_dir / label_name / f'{item_index}.wav'),
                    'label': label_name,
                })
        manifest.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
        dataset = AudioDataset(manifest, sample_rate=16000)
        self.assertEqual(len(dataset), 4)
        self.assertEqual(sorted(dataset.classes), ['class_a', 'class_b'])
        waveform = load_audio(self.data_dir / 'class_a' / '0.wav', sample_rate=16000)
        self.assertEqual(waveform.shape, (1, 1600))
        self.assertTrue(torch.isfinite(waveform).all())
        self.assertLessEqual(float(waveform.abs().max()), 1.0)
        resampled = load_audio(self.data_dir / 'class_a' / '0.wav', sample_rate=8000)
        self.assertEqual(resampled.shape, (1, 800))
        empty_dir = self.root / 'empty'
        empty_dir.mkdir()
        with self.assertRaises(ValueError):
            AudioDataset(empty_dir)


class TestAudioAutoencoderPipeline(AudioTestBase):
    def test_causal_audio_vae_builder(self) -> None:
        from codon.block.vae import CausalAudioVAE
        from codon.pipeline.audio.common import build_audio_autoencoder

        model = build_audio_autoencoder('causal_audio_vae', {'sample_rate': 16000})
        self.assertIsInstance(model, CausalAudioVAE)
        self.assertEqual(model.hop_length, 320)
        self.assertEqual(model.parameter_counts()['total'], 42_000_000)

    def test_dac_autoencoder_train_eval_and_reconstruct(self) -> None:
        model_kwargs = {
            'encoder_dim': 4,
            'encoder_rates': [2, 2],
            'latent_dim': 8,
            'decoder_dim': 8,
            'decoder_rates': [2, 2],
            'n_codebooks': 2,
            'codebook_size': 16,
            'codebook_dim': 4,
            'sample_rate': 16000,
        }
        config = AudioAutoencoderConfig(
            autoencoder_type='dac',
            model_kwargs=model_kwargs,
            sample_rate=16000,
            duration=0.05,
            batch_size=2,
            recon_loss='l1',
            recon_weight=1.0,
            quant_weight=0.5,
            compiled=False,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.ckpt_dir),
        )
        pipeline = AudioAutoencoderPipeline(config)
        dataset = self.make_dataset(duration=0.05)
        metrics = pipeline.train(dataset, num_epochs=1, steps_per_epoch=1)
        self.assertIn('loss/train', metrics)
        self.assertIn('loss/recon', metrics)
        self.assertIn('loss/quant', metrics)
        evaluation = pipeline.evaluate(dataset)
        self.assertIn('loss/eval', evaluation)
        self.assertIn('snr/eval', evaluation)
        reconstructed = pipeline.reconstruct(torch.randn(2, 1, 800))
        self.assertEqual(reconstructed.shape, (2, 1, 800))
        self.assertTrue(torch.isfinite(reconstructed).all())

        # Validation errors.
        with self.assertRaises(ValueError):
            AudioAutoencoderConfig(autoencoder_type='unknown', sample_rate=16000, ckpt_dir=str(self.ckpt_dir))
            AudioAutoencoderPipeline(AudioAutoencoderConfig(
                autoencoder_type='unknown', sample_rate=16000, ckpt_dir=str(self.ckpt_dir)))
        with self.assertRaises(ValueError):
            AudioAutoencoderPipeline(AudioAutoencoderConfig(
                model_kwargs=model_kwargs, recon_loss='huber', sample_rate=16000, ckpt_dir=str(self.ckpt_dir)))


class TestAudioClassificationPipeline(AudioTestBase):
    def test_whisper_tiny_classifier_train_eval(self) -> None:
        encoder_kwargs = {
            'num_mel_bins': 80,
            'model_dim': 32,
            'num_layers': 1,
            'num_heads': 2,
            'ffn_dim': 64,
            'max_source_positions': 64,
            'pool_stride': 2,
        }
        config = AudioClassificationConfig(
            encoder='whisper_tiny',
            encoder_kwargs=encoder_kwargs,
            num_classes=2,
            sample_rate=16000,
            duration=0.25,
            num_mel_bins=80,
            max_frames=64,
            batch_size=2,
            compiled=False,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.ckpt_dir),
        )
        pipeline = AudioClassificationPipeline(config)
        self.assertIsInstance(pipeline.model, WhisperAudioClassifier)
        mel_dataset = AudioDataset(
            self.data_dir,
            sample_rate=16000,
            transforms=[
                AudioToWaveform(sample_rate=16000, duration=0.25),
                WaveformToMel(num_mel_bins=80, sample_rate=16000, max_frames=64),
            ],
        )
        metrics = pipeline.train(mel_dataset, num_epochs=1, steps_per_epoch=1)
        self.assertIn('loss/train', metrics)
        self.assertIn('acc/train', metrics)
        evaluation = pipeline.evaluate(mel_dataset)
        self.assertIn('loss/eval', evaluation)
        self.assertIn('acc/eval', evaluation)
        logits = pipeline.model(torch.randn(2, 80, 64, device=pipeline.device))
        self.assertEqual(logits.shape, (2, 2))

        with self.assertRaises(ValueError):
            AudioClassificationPipeline(AudioClassificationConfig(
                num_classes=2, sample_rate=16000, encoder='unknown', ckpt_dir=str(self.ckpt_dir)))
        with self.assertRaises(ValueError):
            AudioClassificationConfig(num_classes=0, sample_rate=16000, ckpt_dir=str(self.ckpt_dir))
            AudioClassificationPipeline(AudioClassificationConfig(
                num_classes=0, sample_rate=16000, ckpt_dir=str(self.ckpt_dir)))


class TestAudioDiffusionPipeline(AudioTestBase):
    def test_waveform_ddpm_train_sample_and_cfg(self) -> None:
        config = AudioDiffusionConfig(
            mode='waveform',
            diffusion_type='ddpm',
            patch_size=4,
            num_classes=2,
            class_dropout_prob=0.1,
            dit_kwargs={
                'hidden_size': 32,
                'depth': 2,
                'num_heads': 2,
                'in_channels': 1,
                'out_channels': 1,
            },
            sample_rate=16000,
            duration=0.25,
            batch_size=2,
            num_train_timesteps=10,
            eval_num_steps=2,
            eval_num_samples=2,
            compiled=False,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.ckpt_dir),
        )
        pipeline = AudioDiffusionPipeline(config)
        dataset = self.make_dataset(duration=0.25)
        metrics = pipeline.train(dataset, num_epochs=1, steps_per_epoch=1)
        self.assertIn('loss/train', metrics)
        self.assertIn('loss/diffusion', metrics)
        evaluation = pipeline.evaluate(dataset)
        self.assertIn('loss/eval', evaluation)
        sampled = pipeline.sample(2, labels=torch.tensor([0, 1]), guidance_scale=1.5)
        self.assertEqual(sampled.shape, (2, 1, 4000))
        self.assertTrue(torch.isfinite(sampled).all())
        self.assertLessEqual(float(sampled.abs().max()), 1.0)
        unconditional = pipeline.sample(1)
        self.assertEqual(unconditional.shape, (1, 1, 4000))

        with self.assertRaises(ValueError):
            AudioDiffusionConfig(mode='video', sample_rate=16000, ckpt_dir=str(self.ckpt_dir))
            AudioDiffusionPipeline(AudioDiffusionConfig(mode='video', sample_rate=16000, ckpt_dir=str(self.ckpt_dir)))
        with self.assertRaises(ValueError):
            AudioDiffusionPipeline(AudioDiffusionConfig(
                mode='waveform', diffusion_type='flow', dit_kwargs={'hidden_size': 16, 'depth': 1, 'num_heads': 2},
                repa_weight=0.1, repa_depth=2, sample_rate=16000, ckpt_dir=str(self.ckpt_dir)))

    def test_latent_flow_with_repa_train_and_sample(self) -> None:
        try:
            import torchaudio  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest('torchaudio is not installed')
        config = AudioDiffusionConfig(
            mode='latent',
            diffusion_type='flow',
            patch_size=4,
            num_classes=2,
            autoencoder_type='dac',
            autoencoder_kwargs={
                'encoder_dim': 4,
                'encoder_rates': [2, 2],
                'latent_dim': 16,
                'decoder_dim': 8,
                'decoder_rates': [2, 2],
                'n_codebooks': 2,
                'codebook_size': 16,
                'codebook_dim': 4,
                'sample_rate': 16000,
            },
            dit_kwargs={
                'hidden_size': 32,
                'depth': 2,
                'num_heads': 2,
                'in_channels': 16,
                'out_channels': 16,
            },
            repa_weight=0.5,
            repa_depth=1,
            repa_encoder='whisper_tiny',
            repa_encoder_kwargs={
                'num_mel_bins': 80,
                'model_dim': 16,
                'num_layers': 1,
                'num_heads': 2,
                'ffn_dim': 32,
                'max_source_positions': 128,
                'pool_stride': 2,
            },
            repa_projector_dim=32,
            sample_rate=16000,
            duration=0.25,
            batch_size=2,
            eval_num_steps=2,
            eval_num_samples=2,
            compiled=False,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.ckpt_dir),
        )
        pipeline = AudioDiffusionPipeline(config)
        self.assertIsNotNone(pipeline.autoencoder)
        dataset = self.make_dataset(duration=0.25)
        metrics = pipeline.train(dataset, num_epochs=1, steps_per_epoch=1)
        self.assertIn('loss/repa', metrics)
        self.assertTrue(np.isfinite(metrics['loss/repa']))
        sampled = pipeline.sample(2, labels=torch.tensor([0, 1]))
        self.assertEqual(sampled.shape, (2, 1, 4000))
        self.assertTrue(torch.isfinite(sampled).all())

        # Validation.
        with self.assertRaises(ValueError):
            AudioDiffusionPipeline(AudioDiffusionConfig(
                mode='waveform', diffusion_type='unknown', sample_rate=16000, ckpt_dir=str(self.ckpt_dir)))
        with self.assertRaises(ValueError):
            AudioDiffusionPipeline(AudioDiffusionConfig(
                mode='latent', autoencoder_type='unknown', sample_rate=16000, ckpt_dir=str(self.ckpt_dir)))


class TestResearchPipelineAdapter(AudioTestBase):
    def test_research_model_adapter_trains_in_audio_pipeline(self) -> None:
        from research.model import CausalAudioVAE, CausalAudioVAEOutput
        from research.train_pipeline import PipelineCausalAudioVAE, StopAtStep

        encoder_config = {
            'input_channels': 1,
            'stem_channels': (8, 16),
            'model_dim': 32,
            'num_layers': 2,
            'num_heads': 2,
            'swiglu_hidden': 64,
            'latent_dim': 8,
            'kernel_size': 3,
            'strides': (4, 4, 4),
            'window_size': 8,
        }
        decoder_config = {
            'latent_dim': 8,
            'model_dim': 32,
            'up_channels': (32, 16, 8),
            'num_res_blocks': (1, 1, 1),
            'strides': (4, 4, 4),
            'kernel_size': 3,
            'final_kernel_size': 3,
            'output_channels': 1,
            'final_bias': True,
        }
        adapter = PipelineCausalAudioVAE(
            encoder_config=encoder_config,
            decoder_config=decoder_config,
            sample_rate=16000,
        )
        research_model = CausalAudioVAE(
            encoder_config=encoder_config,
            decoder_config=decoder_config,
            sample_rate=16000,
        )
        self.assertEqual(list(adapter.state_dict()), list(research_model.state_dict()))
        self.assertEqual(adapter.hop_length, 64)

        output = adapter(torch.randn(2, 1, 800), sample_rate=16000)
        self.assertIsInstance(output, CausalAudioVAEOutput)
        self.assertEqual(output.reconstruction.shape, (2, 1, 800))
        self.assertEqual(output.latent.shape, (2, 8, 13))
        self.assertTrue(torch.isfinite(output.reconstruction).all())

        config = AudioAutoencoderConfig(
            autoencoder_type='causal_audio_vae',
            model_kwargs={},
            sample_rate=16000,
            duration=0.05,
            batch_size=2,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.ckpt_dir),
            device='cpu',
            seed=0,
        )
        pipeline = AudioAutoencoderPipeline(config, model=adapter, callbacks=[StopAtStep(1)])
        metrics = pipeline.train(self.make_dataset(duration=0.05), num_epochs=5, steps_per_epoch=1)
        self.assertEqual(pipeline.state.global_step, 1)
        self.assertIn('loss/train', metrics)
        self.assertIn('loss/recon', metrics)
        reconstructed = pipeline.reconstruct(torch.randn(2, 1, 800))
        self.assertEqual(reconstructed.shape, (2, 1, 800))
        self.assertTrue(torch.isfinite(reconstructed).all())


    def test_parser_has_no_default_step_limit(self) -> None:
        from research.train_pipeline import (
            DEFAULT_SCHEDULE_STEPS,
            UNLIMITED_EPOCHS,
            _resolve_effective_batch_size,
            _resolve_end_epoch,
            _resolve_schedule_steps,
            _resolve_steps_per_epoch,
            build_parser,
        )

        defaults = build_parser().parse_args([])
        self.assertIsNone(defaults.max_steps)
        self.assertIsNone(defaults.epochs)
        self.assertIsNone(defaults.schedule_steps)
        self.assertEqual(defaults.log_every, 0)
        self.assertEqual(defaults.sample_every, 500)
        self.assertEqual(defaults.sample_index, 0)
        # --batch-size is the micro-batch; the pipeline receives the effective
        # accumulated batch and splits it into grad_accum forward chunks.
        self.assertEqual(_resolve_effective_batch_size(defaults), 16)
        self.assertEqual(_resolve_steps_per_epoch(defaults, 1600), 100)
        self.assertEqual(_resolve_steps_per_epoch(defaults, 1), 1)
        capped = build_parser().parse_args(['--steps-per-epoch', '250'])
        self.assertEqual(_resolve_steps_per_epoch(capped, 1600), 100)
        shorter = build_parser().parse_args(['--steps-per-epoch', '50'])
        self.assertEqual(_resolve_steps_per_epoch(shorter, 1600), 50)
        # Unlimited runs still get warmup + cosine over a finite default horizon.
        self.assertEqual(_resolve_schedule_steps(defaults, 100), DEFAULT_SCHEDULE_STEPS)
        from research.train_pipeline import _validate_args

        invalid = build_parser().parse_args([])
        invalid.sample_every = -1
        with self.assertRaises(SystemExit):
            _validate_args(invalid)
        invalid_schedule = build_parser().parse_args(['--schedule-steps', '0'])
        with self.assertRaises(SystemExit):
            _validate_args(invalid_schedule)
        self.assertEqual(
            _resolve_end_epoch(defaults, start_epoch=2, start_step=5, steps_per_epoch=3),
            2 + UNLIMITED_EPOCHS,
        )
        bounded = build_parser().parse_args(['--max-steps', '10', '--epochs', '2'])
        self.assertEqual((bounded.max_steps, bounded.epochs), (10, 2))
        self.assertEqual(
            _resolve_end_epoch(bounded, start_epoch=0, start_step=0, steps_per_epoch=3), 2
        )
        self.assertEqual(_resolve_schedule_steps(bounded, 3), 6)
        steps_only = build_parser().parse_args(['--max-steps', '10'])
        self.assertEqual(
            _resolve_end_epoch(steps_only, start_epoch=0, start_step=0, steps_per_epoch=3), 4
        )
        self.assertEqual(_resolve_schedule_steps(steps_only, 3), 10)
        scheduled = build_parser().parse_args(['--schedule-steps', '50'])
        self.assertEqual(_resolve_schedule_steps(scheduled, 3), 50)

    def test_quiet_progress_and_checkpoint_callbacks(self) -> None:
        import contextlib
        import io

        from codon.pipeline.callbacks import AutoCheckpoint, ProgressBar
        from research.train_pipeline import CleanProgressBar, QuietAutoCheckpoint

        class FakeState:
            global_step = 0
            epoch = 0
            interrupted = False
            phase = None

        class FakePipeline:
            def __init__(self) -> None:
                self.state = FakeState()
                self.total_steps = 10**9
                self.saved = []

            def save_checkpoint(self, path, wait=True, stream_shards=False):
                self.saved.append((path, wait))
                return path

        pipeline = FakePipeline()
        self.assertIsInstance(CleanProgressBar(pipeline, total=None), ProgressBar)
        self.assertIsNone(CleanProgressBar(pipeline, total=None)._total(pipeline))
        self.assertEqual(CleanProgressBar(pipeline, total=123)._total(pipeline), 123)
        self.assertEqual(ProgressBar(pipeline)._total(pipeline), 10**9)
        per_epoch = CleanProgressBar(pipeline, epoch_total=4)
        self.assertEqual(per_epoch._total(pipeline), 4)
        captured = io.StringIO()
        with contextlib.redirect_stderr(captured):
            per_epoch.on_train_start(pipeline)
            per_epoch.on_epoch_start(pipeline)
            self.assertEqual(per_epoch.pbar.total, 4)
            self.assertEqual(per_epoch.pbar.n, 0)
            self.assertIn('E1', per_epoch.pbar.desc)
            pipeline.state.global_step = 1
            per_epoch.on_step_end(pipeline, {'loss/train': 1.0, 'lr': 1e-3})
            self.assertEqual(per_epoch.pbar.n, 1)
            pipeline.state.epoch = 1
            per_epoch.on_epoch_start(pipeline)
            self.assertEqual(per_epoch.pbar.n, 0)
            self.assertIn('E2', per_epoch.pbar.desc)
            per_epoch.on_train_end(pipeline)
            self.assertIsNone(per_epoch.pbar)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = QuietAutoCheckpoint(pipeline, directory=tmp, every_steps=1)
            self.assertIsInstance(ckpt, AutoCheckpoint)
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                ckpt._save('last')
                ckpt._save('final')
            self.assertEqual(captured.getvalue(), '')
            self.assertEqual(
                [Path(path).name for path, _ in pipeline.saved], ['last.pt', 'final.pt']
            )
            self.assertTrue(all(wait is True for _, wait in pipeline.saved))

    def test_periodic_mel_sample_callback(self) -> None:
        import wave as wave_mod

        from research.train_pipeline import (
            MelSampleCallback,
            PipelineCausalAudioVAE,
            StopAtStep,
            load_reference_sample,
        )

        dataset = self.make_dataset(duration=0.05)
        reference = load_reference_sample(dataset, 0)
        self.assertEqual(reference.shape, (1, 1, 800))
        self.assertEqual(reference.dtype, torch.float32)

        encoder_config = {
            'input_channels': 1,
            'stem_channels': (8, 16),
            'model_dim': 32,
            'num_layers': 2,
            'num_heads': 2,
            'swiglu_hidden': 64,
            'latent_dim': 8,
            'kernel_size': 3,
            'strides': (4, 4, 4),
            'window_size': 8,
        }
        decoder_config = {
            'latent_dim': 8,
            'model_dim': 32,
            'up_channels': (32, 16, 8),
            'num_res_blocks': (1, 1, 1),
            'strides': (4, 4, 4),
            'kernel_size': 3,
            'final_kernel_size': 3,
            'output_channels': 1,
            'final_bias': True,
        }
        adapter = PipelineCausalAudioVAE(
            encoder_config=encoder_config,
            decoder_config=decoder_config,
            sample_rate=16000,
        )
        config = AudioAutoencoderConfig(
            autoencoder_type='causal_audio_vae',
            model_kwargs={},
            sample_rate=16000,
            duration=0.05,
            batch_size=2,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.ckpt_dir),
            device='cpu',
            seed=0,
        )
        pipeline = AudioAutoencoderPipeline(config, model=adapter, callbacks=[StopAtStep(2)])
        samples_dir = self.root / 'samples'
        callback = MelSampleCallback(
            pipeline,
            reference=reference,
            directory=samples_dir,
            every_steps=1,
            sample_rate=16000,
        )
        pipeline.callbacks.append(callback)
        metrics = pipeline.train(dataset, num_epochs=3, steps_per_epoch=1)
        self.assertEqual(pipeline.state.global_step, 2)
        self.assertIn('loss/train', metrics)
        self.assertEqual(callback._last_step, 2)
        self.assertEqual(
            sorted(path.name for path in samples_dir.iterdir()),
            ['step_00000001', 'step_00000002'],
        )
        for step_name in ('step_00000001', 'step_00000002'):
            sample_dir = samples_dir / step_name
            self.assertGreater((sample_dir / 'mel_comparison.png').stat().st_size, 0)
            for wav_name in ('original.wav', 'reconstructed.wav'):
                with wave_mod.open(str(sample_dir / wav_name), 'rb') as handle:
                    self.assertEqual(handle.getnchannels(), 1)
                    self.assertEqual(handle.getframerate(), 16000)
                    self.assertEqual(handle.getnframes(), 800)

    def test_research_pipeline_scores_aligned_reconstruction(self) -> None:
        import math

        from research.model import align_reconstruction
        from research.train_pipeline import (
            PipelineCausalAudioVAE,
            ResearchAudioAutoencoderPipeline,
        )

        recon = torch.arange(10.0).reshape(1, 1, 10)
        target = torch.arange(10.0, 20.0).reshape(1, 1, 10)
        aligned_recon, aligned_target = align_reconstruction(recon, target, 3)
        self.assertEqual(aligned_recon.shape, (1, 1, 7))
        self.assertTrue(torch.equal(aligned_recon, recon[..., 3:]))
        self.assertTrue(torch.equal(aligned_target, target[..., :-3]))
        short = torch.ones(1, 1, 4)
        self.assertIs(align_reconstruction(short, short, 4)[0], short)
        with self.assertRaises(ValueError):
            align_reconstruction(torch.ones(1, 1, 4), torch.ones(1, 1, 5), 2)

        encoder_config = {
            'input_channels': 1,
            'stem_channels': (8, 16),
            'model_dim': 32,
            'num_layers': 2,
            'num_heads': 2,
            'swiglu_hidden': 64,
            'latent_dim': 8,
            'kernel_size': 3,
            'strides': (4, 4, 4),
            'window_size': 8,
        }
        decoder_config = {
            'latent_dim': 8,
            'model_dim': 32,
            'up_channels': (32, 16, 8),
            'num_res_blocks': (1, 1, 1),
            'strides': (4, 4, 4),
            'kernel_size': 3,
            'final_kernel_size': 3,
            'output_channels': 1,
            'final_bias': True,
        }
        adapter = PipelineCausalAudioVAE(
            encoder_config=encoder_config,
            decoder_config=decoder_config,
            sample_rate=16000,
        )
        config = AudioAutoencoderConfig(
            autoencoder_type='causal_audio_vae',
            model_kwargs={},
            sample_rate=16000,
            duration=0.05,
            batch_size=2,
            use_ema=False,
            use_progress=False,
            save_every_steps=0,
            ckpt_dir=str(self.ckpt_dir),
            device='cpu',
            seed=0,
        )
        pipeline = ResearchAudioAutoencoderPipeline(config, model=adapter, callbacks=[])
        self.assertEqual(pipeline._alignment_shift(), 64)
        long_recon = torch.arange(200.0).reshape(1, 1, 200)
        long_target = torch.arange(200.0, 400.0).reshape(1, 1, 200)
        pair = pipeline._aligned_pair(long_recon, long_target)
        self.assertEqual(pair[0].shape[-1], 136)
        self.assertTrue(torch.equal(pair[0], long_recon[..., 64:]))
        self.assertTrue(torch.equal(pair[1], long_target[..., :-64]))

        audio = torch.randn(2, 1, 800)
        output = adapter(audio, sample_rate=16000)
        expected = torch.nn.functional.l1_loss(
            *align_reconstruction(output.reconstruction, audio, adapter.hop_length)
        )
        actual = pipeline._recon_loss(output.reconstruction, audio)
        self.assertTrue(torch.allclose(actual, expected))

        metrics = pipeline.train(self.make_dataset(duration=0.05), num_epochs=1, steps_per_epoch=2)
        self.assertIn('loss/train', metrics)
        self.assertIn('loss/recon', metrics)
        eval_metrics = pipeline.evaluate(self.make_dataset(duration=0.05))
        self.assertIn('loss/eval', eval_metrics)
        self.assertIn('snr/eval', eval_metrics)
        self.assertTrue(math.isfinite(eval_metrics['loss/eval']))
        self.assertTrue(math.isfinite(eval_metrics['snr/eval']))


class TestAudioConfigAndCli(unittest.TestCase):
    def test_defaults(self) -> None:
        config = AudioConfig()
        self.assertEqual(config.sample_rate, 16000)
        self.assertEqual(config.duration, 1.0)
        self.assertFalse(config.compiled)
        self.assertEqual(AudioAutoencoderConfig().sample_rate, 44100)
        self.assertEqual(AudioClassificationConfig().sample_rate, 16000)
        self.assertEqual(AudioClassificationConfig().duration, 30.0)
        self.assertEqual(AudioDiffusionConfig().sample_rate, 44100)
        self.assertEqual(AudioDiffusionConfig().mode, 'latent')

    def test_cli_help(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, str(repo / 'start' / 'audio.py'), '--help'],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn('--task', result.stdout)
        self.assertIn('classification', result.stdout)
        self.assertIn('autoencoder', result.stdout)
        self.assertIn('diffusion', result.stdout)


if __name__ == '__main__':
    unittest.main()
