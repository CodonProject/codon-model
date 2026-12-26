import math
import unittest

import torch
from PIL import Image

from codon.motif.motif_v1 import MotifV1
from codon.pipeline.image import (
    ImageAutoencoderConfig,
    ImageAutoencoderPipeline,
    ImageClassificationConfig,
    ImageClassificationPipeline,
    ImageDiffusionConfig,
    ImageDiffusionPipeline,
    ImageToTensor,
    VisionClassifier,
    config_value_to_plain,
)


TINY_MOTIF_KWARGS = dict(
    in_features=3,
    out_features=3,
    patch_size=4,
    latent_dim=8,
    num_heads=2,
    num_kv_heads=1,
    codebook_dim=4,
    base_channels=8,
    encoder_use_attention=False,
    decoder_use_attention=False,
    encoder_depth_level=1,
    decoder_depth_level=1,
)

TINY_DIT_KWARGS = dict(
    hidden_size=32,
    depth=2,
    num_heads=4,
    patch_size=4,
)


class TestImagePipeline(unittest.TestCase):
    def test_image_to_tensor(self) -> None:
        pil = Image.new('RGB', (20, 12), color=(255, 0, 0))
        tensor = ImageToTensor(image_size=16, value_range='-11')(pil)
        self.assertEqual(tuple(tensor.shape), (3, 16, 16))
        self.assertAlmostEqual(float(tensor.max()), 1.0, places=5)
        self.assertAlmostEqual(float(tensor.min()), -1.0, places=5)
        batch = ImageToTensor(image_size=16, value_range='01')(torch.rand(2, 3, 12, 20))
        self.assertEqual(tuple(batch.shape), (2, 3, 16, 16))

    def test_motif_v1_batch_and_latent_roundtrip(self) -> None:
        model = MotifV1(**TINY_MOTIF_KWARGS)
        x = torch.rand(2, 3, 16, 16)
        latent = model.encode_latent(x)
        self.assertEqual(tuple(latent.shape), (2, 8, 4, 4))
        reconstructed = model.decode_latent(latent)
        self.assertEqual(tuple(reconstructed.shape), (2, 3, 16, 16))
        output = model(x)
        self.assertEqual(tuple(output.reconstruction.shape), (2, 3, 16, 16))

    def test_classification_pipeline(self) -> None:
        config = ImageClassificationConfig(
            backbone='resnet',
            backbone_kwargs={'layers': [1, 1, 1, 1], 'base_channels': 8},
            num_classes=3,
            image_size=32,
            batch_size=2,
            use_progress=False,
            save_every_steps=0,
            device='cpu',
            use_ema=True,
            compiled=False,
            max_steps=4,
        )
        self.assertIsInstance(config.backbone_kwargs, object)
        self.assertEqual(config_value_to_plain(config.backbone_kwargs)['base_channels'], 8)
        pipeline = ImageClassificationPipeline(config)
        self.assertIsInstance(pipeline._model, VisionClassifier)
        pipeline.setup()
        images = torch.rand(2, 3, 32, 32)
        labels = torch.tensor([0, 2])
        metrics = pipeline.train_step({'image': images, 'label': labels})
        self.assertIn('loss/train', metrics)
        self.assertIn('acc/train', metrics)
        self.assertTrue(math.isfinite(metrics['loss/train']))
        eval_metrics = pipeline.evaluate([{'image': images, 'label': labels}])
        self.assertIn('acc/eval', eval_metrics)

    def test_diffusion_pixel_flow_and_sampling(self) -> None:
        config = ImageDiffusionConfig(
            mode='pixel',
            diffusion_type='flow',
            num_classes=3,
            class_dropout_prob=0.2,
            image_size=16,
            batch_size=2,
            dit_kwargs=dict(TINY_DIT_KWARGS),
            use_progress=False,
            save_every_steps=0,
            device='cpu',
            use_ema=True,
            compiled=False,
            max_steps=4,
        )
        pipeline = ImageDiffusionPipeline(config)
        pipeline.setup()
        images = torch.rand(2, 3, 16, 16) * 2 - 1
        labels = torch.tensor([0, 2])
        metrics = pipeline.train_step({'image': images, 'label': labels})
        self.assertIn('loss/train', metrics)
        self.assertIn('loss/diffusion', metrics)
        self.assertTrue(math.isfinite(metrics['loss/train']))
        generator = torch.Generator().manual_seed(0)
        samples = pipeline.sample(
            2,
            labels=torch.tensor([1, 2]),
            guidance_scale=2.0,
            num_inference_steps=3,
            generator=generator,
        )
        self.assertEqual(tuple(samples.shape), (2, 3, 16, 16))
        self.assertTrue(torch.isfinite(samples).all())
        self.assertGreaterEqual(float(samples.min()), -1.0001)
        self.assertLessEqual(float(samples.max()), 1.0001)

    def test_diffusion_latent_ddpm_repa_and_sampling(self) -> None:
        config = ImageDiffusionConfig(
            mode='latent',
            diffusion_type='ddpm',
            num_train_timesteps=4,
            num_classes=2,
            class_dropout_prob=0.1,
            autoencoder_kwargs=dict(TINY_MOTIF_KWARGS),
            dit_kwargs={
                'hidden_size': 32,
                'depth': 2,
                'num_heads': 4,
                'patch_size': 2,
            },
            image_size=16,
            batch_size=2,
            repa_weight=0.1,
            repa_depth=1,
            repa_encoder_kwargs={
                'img_size': 16,
                'patch_size': 8,
                'embed_dim': 32,
                'depth': 1,
                'num_heads': 4,
            },
            eval_num_steps=2,
            use_progress=False,
            save_every_steps=0,
            device='cpu',
            use_ema=True,
            compiled=False,
            max_steps=4,
        )
        pipeline = ImageDiffusionPipeline(config)
        pipeline.setup()
        images = torch.rand(2, 3, 16, 16) * 2 - 1
        labels = torch.tensor([0, 1])
        metrics = pipeline.train_step({'image': images, 'label': labels})
        self.assertIn('loss/repa', metrics)
        self.assertTrue(math.isfinite(metrics['loss/train']))
        self.assertTrue(all(not parameter.requires_grad for parameter in pipeline._autoencoder.parameters()))
        self.assertFalse(pipeline._repa_encoder.training)
        samples = pipeline.sample(
            2,
            labels=torch.tensor([1, 0]),
            guidance_scale=2.0,
            num_inference_steps=2,
            generator=torch.Generator().manual_seed(1),
        )
        self.assertEqual(tuple(samples.shape), (2, 3, 16, 16))
        self.assertTrue(torch.isfinite(samples).all())

    def test_diffusion_validation(self) -> None:
        base = dict(
            mode='pixel',
            image_size=16,
            dit_kwargs=dict(TINY_DIT_KWARGS),
            use_progress=False,
            save_every_steps=0,
            device='cpu',
        )
        with self.assertRaises(ValueError):
            ImageDiffusionPipeline(ImageDiffusionConfig(**{**base, 'value_range': '01'}))
        with self.assertRaises(ValueError):
            ImageDiffusionPipeline(ImageDiffusionConfig(**{**base, 'mode': 'video'}))
        bad = dict(TINY_DIT_KWARGS)
        bad['learn_sigma'] = True
        with self.assertRaises(ValueError):
            ImageDiffusionPipeline(ImageDiffusionConfig(**{**base, 'dit_kwargs': bad}))
        with self.assertRaises(ValueError):
            ImageDiffusionPipeline(ImageDiffusionConfig(**{**base, 'repa_weight': 0.1, 'repa_depth': 99}))


if __name__ == '__main__':
    unittest.main()
