import unittest

import torch

from codon.impl import DAC, DACOutput
from codon.motif import (
    AutoencoderVisionModel,
    AutoVisionDecoderOutput,
    AutoVisionEncoderOutput,
    MotifV1,
)
from codon.model.types import (
    Autoencoder,
    AutoencoderOutput,
    AudioAutoencoder,
    ImageAutoencoder,
)


class TestAutoencoderBase(unittest.TestCase):
    def test_base_interface_raises(self):
        for model in (Autoencoder(), AudioAutoencoder(), ImageAutoencoder()):
            with self.assertRaises(NotImplementedError):
                model.encode(torch.zeros(1, 1, 8))
            with self.assertRaises(NotImplementedError):
                model.decode(AutoencoderOutput())
            with self.assertRaises(NotImplementedError):
                model.forward(torch.zeros(1, 1, 8))

        vision = AutoencoderVisionModel()
        with self.assertRaises(NotImplementedError):
            vision.encode(torch.zeros(1, 3, 8, 8))
        with self.assertRaises(NotImplementedError):
            vision.decode(AutoVisionEncoderOutput())
        with self.assertRaises(NotImplementedError):
            vision.forward(torch.zeros(1, 3, 8, 8))

    def test_reserved_metadata(self):
        self.assertIsNone(Autoencoder.modality)
        self.assertIsNone(Autoencoder.latent_dim)
        self.assertIsNone(Autoencoder.latent_channels)
        self.assertEqual(Autoencoder.scaling_factor, 1.0)
        self.assertEqual(AudioAutoencoder.modality, 'audio')
        self.assertIsNone(AudioAutoencoder.sample_rate)
        self.assertIsNone(AudioAutoencoder.hop_length)
        self.assertEqual(ImageAutoencoder.modality, 'image')
        self.assertIsNone(ImageAutoencoder.in_channels)
        self.assertIsNone(ImageAutoencoder.out_channels)
        self.assertIsNone(ImageAutoencoder.downsample_factor)

    def test_forward_must_accept_x_or_kwargs(self):
        with self.assertRaises(TypeError):
            class BadForward(Autoencoder):
                def forward(self, image):
                    return AutoencoderOutput(reconstruction=image)

        class KwargsForward(Autoencoder):
            def forward(self, **kwargs):
                return AutoencoderOutput(latent=kwargs['latent'])

        class XForward(Autoencoder):
            def forward(self, x):
                return AutoencoderOutput(reconstruction=x)

        latent = torch.zeros(2)
        self.assertIs(KwargsForward().forward(latent=latent).latent, latent)
        x = torch.randn(3)
        self.assertIs(XForward().forward(x).reconstruction, x)

    def test_invalid_modality_rejected(self):
        with self.assertRaises(TypeError):
            class VideoAutoencoder(Autoencoder):
                modality = 'video'


class TestModalityHelpers(unittest.TestCase):
    def test_audio_preprocess(self):
        class TinyAudio(AudioAutoencoder):
            sample_rate = 16000
            hop_length = 4

        model = TinyAudio()
        x = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5)
        padded = model.preprocess(x, sample_rate=16000)
        self.assertEqual(padded.shape, (2, 3, 8))
        self.assertTrue(torch.equal(padded[..., :5], x))
        self.assertEqual(padded[..., 5:].abs().sum().item(), 0.0)
        # No sample rate given: the declared sample rate is used.
        self.assertTrue(torch.equal(model.preprocess(x), padded))
        # Already aligned: the tensor is returned untouched.
        aligned = torch.randn(1, 1, 8)
        self.assertIs(model.preprocess(aligned), aligned)
        with self.assertRaises(ValueError):
            model.preprocess(x, sample_rate=8000)

        # Undeclared metadata: the waveform is returned untouched.
        plain = AudioAutoencoder()
        self.assertIs(plain.preprocess(x), x)

    def test_image_alignment_helpers(self):
        class TinyImage(ImageAutoencoder):
            downsample_factor = 4

        model = TinyImage()
        image = torch.randn(2, 3, 5, 7)
        padded, shape = model.pad_to_multiple(image)
        self.assertEqual(shape, (5, 7))
        self.assertEqual(padded.shape, (2, 3, 8, 8))
        self.assertTrue(torch.equal(padded[..., :5, :7], image))
        self.assertEqual(padded[..., 5:, :].abs().sum().item(), 0.0)
        self.assertEqual(padded[..., :, 7:].abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(model.crop_to_shape(padded, shape), image))

        aligned = torch.randn(1, 3, 8, 8)
        same, same_shape = model.pad_to_multiple(aligned)
        self.assertIs(same, aligned)
        self.assertEqual(same_shape, (8, 8))
        # Explicit multiple overrides downsample_factor; 1 disables padding.
        self.assertEqual(model.pad_to_multiple(image, multiple=3)[0].shape, (2, 3, 6, 9))
        self.assertIs(model.pad_to_multiple(image, multiple=1)[0], image)
        self.assertIs(ImageAutoencoder().pad_to_multiple(image)[0], image)


class TestAutoencoderOutput(unittest.TestCase):
    def test_defaults_and_independent_containers(self):
        a = AutoencoderOutput()
        b = AutoencoderOutput()
        self.assertIsNone(a.reconstruction)
        self.assertIsNone(a.latent)
        self.assertIsNone(a.codes)
        self.assertIsNone(a.hidden_states)
        self.assertEqual(a.losses, {})
        self.assertEqual(a.aux, {})
        self.assertIsNot(a.losses, b.losses)
        self.assertIsNot(a.aux, b.aux)

    def test_vision_outputs_inherit_and_sync_aliases(self):
        z = torch.randn(2, 8)
        indices = torch.tensor([[1, 2], [3, 4]])
        loss = torch.tensor(0.5)
        enc = AutoVisionEncoderOutput(
            z_q=z,
            loss=loss,
            indices=indices,
            grid_shape=(1, 2),
            entropy=torch.tensor(1.0),
            perplexity=torch.tensor(2.0),
            hidden_states=torch.randn(2, 8),
        )
        self.assertIsInstance(enc, AutoencoderOutput)
        self.assertIs(enc.latent, z)
        self.assertIs(enc.z_q, z)
        self.assertIs(enc.codes, indices)
        self.assertIs(enc.indices, indices)
        self.assertIs(enc.losses['quant'], loss)
        self.assertEqual(enc.aux['grid_shape'], (1, 2))

        # Construction through the unified AutoencoderOutput field names.
        enc2 = AutoVisionEncoderOutput(
            latent=z,
            codes=indices,
            losses={'quant': loss},
            aux={'grid_shape': (1, 2)},
        )
        self.assertIs(enc2.z_q, z)
        self.assertIs(enc2.indices, indices)
        self.assertIs(enc2.loss, loss)
        self.assertEqual(enc2.grid_shape, (1, 2))

        rec = torch.randn(2, 3, 4, 4)
        dec = AutoVisionDecoderOutput(reconstructed=rec, grid_shape=(1, 2))
        self.assertIsInstance(dec, AutoencoderOutput)
        self.assertIs(dec.reconstruction, rec)
        self.assertIs(dec.reconstructed, rec)
        self.assertEqual(dec.aux['grid_shape'], (1, 2))

        dec2 = AutoVisionDecoderOutput(reconstruction=rec)
        self.assertIs(dec2.reconstructed, rec)


class TestMigratedModels(unittest.TestCase):
    @staticmethod
    def _tiny_dac():
        return DAC(
            encoder_dim=4,
            encoder_rates=[2, 2],
            latent_dim=16,
            decoder_dim=8,
            decoder_rates=[2, 2],
            n_codebooks=2,
            codebook_size=16,
            codebook_dim=4,
            sample_rate=16000,
        )

    @staticmethod
    def _tiny_motif():
        return MotifV1(
            in_features=3,
            out_features=3,
            patch_size=4,
            latent_dim=8,
            num_heads=2,
            num_kv_heads=1,
            codebook_dim=4,
            base_channels=8,
            norm='batch',
            activation='silu',
            encoder_use_attention=False,
            decoder_use_attention=False,
            encoder_depth_level=1,
            decoder_depth_level=1,
        )

    def test_dac_autoencoder_interface(self):
        model = self._tiny_dac()
        self.assertIsInstance(model, AudioAutoencoder)
        self.assertEqual(model.modality, 'audio')
        self.assertEqual(model.sample_rate, 16000)
        self.assertEqual(model.hop_length, 4)
        self.assertEqual(model.latent_dim, 16)
        self.assertEqual(model.latent_channels, 16)
        self.assertEqual(model.scaling_factor, 1.0)

        wave = torch.randn(1, 1, 37)
        out = model(wave, sample_rate=16000)
        self.assertIsInstance(out, DACOutput)
        self.assertIsInstance(out, AutoencoderOutput)
        self.assertEqual(out.reconstruction.shape, (1, 1, 37))
        self.assertEqual(out.latent.shape, (1, 16, 10))
        self.assertEqual(out.codes.shape, (1, 2, 10))
        self.assertEqual(out.latents.shape, (1, 8, 10))
        self.assertEqual(set(out.losses), {'vq/commitment_loss', 'vq/codebook_loss'})
        self.assertEqual(out.aux['length'], 37)
        self.assertIsNotNone(out.hidden_states)
        self.assertEqual(out.hidden_states.shape, (1, 16, 10))
        self.assertTrue(torch.equal(model.decode(out), model.decode(out.latent)))

        model.eval()
        with torch.no_grad():
            enc = model.encode(model.preprocess(wave), n_quantizers=1)
            self.assertIsInstance(enc, DACOutput)
            self.assertIsNone(enc.reconstruction)
            self.assertEqual(enc.latent.shape, (1, 16, 10))
            self.assertEqual(enc.codes.shape, (1, 1, 10))
            self.assertEqual(model.decode(enc).shape, (1, 1, 40))

        with self.assertRaises(ValueError):
            model(wave, sample_rate=8000)

    def test_motif_v1_autoencoder_interface(self):
        model = self._tiny_motif()
        self.assertIsInstance(model, ImageAutoencoder)
        self.assertIsInstance(model, AutoencoderVisionModel)
        self.assertEqual(model.modality, 'image')
        self.assertEqual(model.in_channels, 3)
        self.assertEqual(model.out_channels, 3)
        self.assertEqual(model.latent_dim, 8)
        self.assertEqual(model.latent_channels, 8)
        self.assertEqual(model.downsample_factor, 4)
        self.assertEqual(model.scaling_factor, 1.0)
        self.assertEqual(model.codebook_size, 16)

        model.eval()
        image = torch.randn(1, 3, 5, 7)
        with torch.no_grad():
            out = model(image)
            self.assertIsInstance(out, AutoVisionEncoderOutput)
            self.assertIsInstance(out, AutoencoderOutput)
            self.assertEqual(out.reconstruction.shape, (1, 3, 5, 7))
            self.assertEqual(out.grid_shape, (2, 2))
            self.assertEqual(out.aux['original_shape'], (5, 7))
            self.assertIs(out.latent, out.z_q)
            self.assertIs(out.codes, out.indices)
            self.assertIs(out.losses['quant'], out.loss)

            no_pad = model(image, pad_to_multiple=False)
            self.assertEqual(no_pad.reconstruction.shape, (1, 3, 4, 4))
            self.assertEqual(no_pad.grid_shape, (1, 1))

            enc = model.encode(image)
            self.assertIsInstance(enc, AutoVisionEncoderOutput)
            self.assertIsNone(enc.reconstruction)
            dec = model.decode(enc)
            self.assertIsInstance(dec, AutoVisionDecoderOutput)
            self.assertIsInstance(dec, AutoencoderOutput)
            self.assertIs(dec.reconstructed, dec.reconstruction)
            self.assertEqual(dec.reconstructed.shape, (1, 3, 4, 4))
            self.assertEqual(dec.grid_shape, (1, 1))


if __name__ == '__main__':
    unittest.main()
