import math
import unittest

import torch

from codon.pipeline.image import ImageAutoencoderConfig, ImageAutoencoderPipeline


class TestMotifV1Train(unittest.TestCase):
    def _pipeline(self) -> ImageAutoencoderPipeline:
        config = ImageAutoencoderConfig(
            model_kwargs={
                'in_features': 3,
                'out_features': 3,
                'patch_size': 4,
                'latent_dim': 8,
                'num_heads': 2,
                'num_kv_heads': 1,
                'codebook_dim': 4,
                'base_channels': 8,
                'encoder_use_attention': False,
                'decoder_use_attention': False,
                'encoder_depth_level': 1,
                'decoder_depth_level': 1,
            },
            image_size=16,
            value_range='01',
            batch_size=2,
            recon_loss='l1',
            recon_weight=1.0,
            quant_weight=1.0,
            perceptual_weight=0.0,
            adv_weight=0.1,
            disc_hidden_dim=8,
            disc_num_layers=2,
            use_progress=False,
            save_every_steps=0,
            device='cpu',
            use_ema=True,
            compiled=False,
            max_steps=4,
        )
        return ImageAutoencoderPipeline(config)

    def test_train_step_and_eval(self) -> None:
        pipeline = self._pipeline()
        pipeline.setup()
        images = torch.rand(2, 3, 16, 16)
        metrics = pipeline.train_step({'image': images})
        for key in ('loss/train', 'loss/recon', 'loss/quant', 'loss/adv', 'loss/disc', 'lr'):
            self.assertIn(key, metrics)
            self.assertTrue(math.isfinite(metrics[key]), key)
        eval_metrics = pipeline.evaluate([{'image': images}])
        self.assertIn('loss/eval', eval_metrics)
        self.assertIn('psnr/eval', eval_metrics)
        self.assertTrue(math.isfinite(eval_metrics['psnr/eval']))

    def test_state_payload_roundtrip(self) -> None:
        pipeline = self._pipeline()
        pipeline.setup()
        images = torch.rand(1, 3, 16, 16)
        pipeline.train_step({'image': images})
        payload = pipeline.state_payload()
        self.assertIn('model', payload)
        self.assertIn('optimizers', payload)
        self.assertIn('discriminator', payload)
        pipeline.load_state_payload(payload)
        self.assertIn('generator', payload['optimizers'])


if __name__ == '__main__':
    unittest.main()
