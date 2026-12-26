'''Streaming chunk-equivalence tests for causal convolutions and the audio VAE.

The key contract: feeding a sequence in arbitrary chunks while carrying the
per-layer state must match a single full-sequence forward pass exactly (up to
floating point round-off), for causal Conv1d (including strides) and causal
ConvTranspose1d. The research audio VAE wires these states together with the
library's sliding-window KV cache.
'''
import unittest

import torch
import torch.nn.functional as F

from codon.block.conv import (
    CausalConv,
    CausalConvState,
    CausalConvTranspose,
    CausalConvTransposeState,
)
from research.model import (
    CausalAudioEncoderState,
    CausalAudioVAE,
    CausalAudioVAEDecoder,
    CausalAudioVAEEncoder,
    count_parameters,
)
from research.params import decoder_param_count, encoder_param_count


def _chunked_forward(module, x, chunks, state_factory):
    state = state_factory()
    outputs = []
    position = 0
    index = 0
    while position < x.shape[-1]:
        size = chunks[index % len(chunks)]
        index += 1
        end = min(position + size, x.shape[-1])
        outputs.append(module(x[..., position:end], state=state))
        position = end
    if not outputs:
        outputs.append(module(x, state=state))
    return torch.cat(outputs, dim=-1), state


class TestCausalConvChunk(unittest.TestCase):
    def test_chunk_equivalence_configs(self):
        torch.manual_seed(0)
        configs = [
            dict(stride=1, dilation=1, kernel_size=3, use_res=True,
                 weight_norm=True, in_channels=4, out_channels=8),
            dict(stride=1, dilation=2, kernel_size=5, use_res=True,
                 weight_norm=False, in_channels=4, out_channels=4),
            dict(stride=2, dilation=1, kernel_size=3, use_res=False,
                 weight_norm=False, in_channels=4, out_channels=6),
            dict(stride=4, dilation=2, kernel_size=5, use_res=False,
                 weight_norm=True, in_channels=3, out_channels=5),
            dict(stride=5, dilation=1, kernel_size=7, use_res=False,
                 weight_norm=False, in_channels=2, out_channels=3),
            dict(stride=2, dilation=1, kernel_size=1, use_res=False,
                 weight_norm=False, in_channels=4, out_channels=4),
        ]
        for cfg in configs:
            conv = CausalConv(
                cfg['in_channels'],
                cfg['out_channels'],
                kernel_size=cfg['kernel_size'],
                dilation=cfg['dilation'],
                norm=None,
                activation=None,
                leaky_relu=0.1,
                use_res=cfg['use_res'],
                dropout=0.0,
                stride=cfg['stride'],
                bias=True,
                weight_norm=cfg['weight_norm'],
            ).eval()
            for length in (1, 2, 7, 17, 53):
                x = torch.randn(2, cfg['in_channels'], length)
                with torch.no_grad():
                    expected = conv(x)
                    actual, state = _chunked_forward(
                        conv, x, [1, 3, 2, 5, 4, 100],
                        lambda: conv.init_state(2),
                    )
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(
                    (actual - expected).abs().max().item(), 1e-5,
                    msg=f'cfg={cfg} length={length}',
                )
                self.assertEqual(state.total, length)

    def test_state_reset_reuse_and_to(self):
        torch.manual_seed(1)
        conv = CausalConv(
            4, 6, kernel_size=3, dilation=2, norm=None, activation=None,
            use_res=False, dropout=0.0, stride=2, weight_norm=False,
        ).eval()
        state = conv.init_state(2, device=torch.device('cpu'))
        self.assertIsInstance(state, CausalConvState)
        x1 = torch.randn(2, 4, 19)
        x2 = torch.randn(2, 4, 13)
        with torch.no_grad():
            full1 = conv(x1)
            out1, _ = _chunked_forward(conv, x1, [4, 9], lambda: state)
            self.assertTrue(torch.allclose(out1, full1, atol=1e-5))
            state.reset()
            self.assertEqual(state.total, 0)
            full2 = conv(x2)
            out2, _ = _chunked_forward(conv, x2, [5, 8], lambda: state)
            self.assertTrue(torch.allclose(out2, full2, atol=1e-5))
        self.assertIs(state.to(device='cpu'), state)
        self.assertIs(state.reset(), state)

    def test_invalid_arguments_and_state(self):
        with self.assertRaises(ValueError):
            CausalConv(4, 4, stride=2, use_res=True)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                CausalConv(4, 4, stride=bad, use_res=False)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                CausalConv(4, 4, kernel_size=bad)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                CausalConv(4, 4, dilation=bad)
        conv = CausalConv(4, 4, use_res=False)
        with self.assertRaises(ValueError):
            conv(torch.randn(4, 12))
        with self.assertRaises(ValueError):
            conv(torch.randn(2, 3, 12))
        with self.assertRaises(TypeError):
            conv(torch.randn(2, 4, 12), state=object())
        with self.assertRaises(ValueError):
            conv.init_state(0)

    def test_zero_length_chunks(self):
        torch.manual_seed(2)
        conv = CausalConv(
            3, 5, kernel_size=3, stride=2, norm=None, activation=None,
            use_res=False, dropout=0.0, weight_norm=False,
        ).eval()
        x = torch.randn(2, 3, 9)
        with torch.no_grad():
            expected = conv(x)
            state = conv.init_state(2)
            out = []
            for chunk in (x[..., :4], x[..., 4:4], x[..., 4:]):
                out.append(conv(chunk, state=state))
            actual = torch.cat(out, dim=-1)
        self.assertEqual(state.total, 9)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5))

    def test_exports(self):
        import codon.block as block
        from codon.block import conv as conv_pkg

        self.assertIs(block.CausalConv, CausalConv)
        self.assertIs(block.CausalConvState, CausalConvState)
        self.assertIs(block.CausalConvTranspose, CausalConvTranspose)
        self.assertIs(block.CausalConvTransposeState, CausalConvTransposeState)
        self.assertFalse(hasattr(block, 'CausalConv1d'))
        self.assertFalse(hasattr(block, 'CausalConv1dState'))
        self.assertFalse(hasattr(block, 'CausalConvTranspose1d'))
        self.assertFalse(hasattr(block, 'CausalConvTranspose1dState'))
        self.assertFalse(hasattr(conv_pkg, 'CausalConv1d'))
        self.assertFalse(hasattr(conv_pkg, 'CausalConv1dState'))
        self.assertFalse(hasattr(conv_pkg, 'CausalConvTranspose1d'))
        self.assertFalse(hasattr(conv_pkg, 'CausalConvTranspose1dState'))


class TestCausalConvND(unittest.TestCase):
    def test_dim2_matches_reference_and_streaming(self):
        torch.manual_seed(10)
        configs = [
            dict(in_channels=4, out_channels=6, kernel_size=3, dilation=1,
                 stride=1, use_res=False),
            dict(in_channels=4, out_channels=4, kernel_size=3, dilation=2,
                 stride=1, use_res=True),
            dict(in_channels=3, out_channels=5, kernel_size=(3, 4),
                 dilation=(1, 2), stride=(2, 3), use_res=False),
        ]
        for cfg in configs:
            conv = CausalConv(
                dim=2, norm=None, activation=None, dropout=0.0,
                weight_norm=False, **cfg,
            ).eval()
            x = torch.randn(2, cfg['in_channels'], 9, 10)
            with torch.no_grad():
                full = conv(x)
                k = conv._kernel_size
                d = conv._dilation
                s = conv._stride
                pads = []
                for axis in reversed(range(2)):
                    pads.extend(((k[axis] - 1) * d[axis], 0))
                ref = F.conv2d(
                    F.pad(x, tuple(pads)), conv.block.conv.weight,
                    conv.block.conv.bias, stride=s, dilation=d,
                )
                if cfg['use_res']:
                    residual = x if cfg['in_channels'] == cfg['out_channels'] else conv.downsample(x)
                    ref = ref + residual
                self.assertEqual(tuple(full.shape), tuple(ref.shape))
                self.assertLess((full - ref).abs().max().item(), 1e-5)

                state = conv.init_state(2)
                self.assertIsInstance(state, CausalConvState)
                parts = []
                position = 0
                sizes = [1, 3, 2, 5, 4, 100]
                index = 0
                while position < x.shape[-1]:
                    end = min(x.shape[-1], position + sizes[index % len(sizes)])
                    index += 1
                    parts.append(conv(x[..., position:end], state=state))
                    position = end
                streamed = torch.cat(parts, dim=-1)
                self.assertEqual(state.total, x.shape[-1])
                self.assertLess((streamed - full).abs().max().item(), 1e-5)

    def test_dim3_matches_reference_and_streaming(self):
        torch.manual_seed(11)
        conv = CausalConv(
            2, 3, kernel_size=3, dim=3, norm=None, activation=None,
            use_res=False, dropout=0.0, weight_norm=False,
        ).eval()
        x = torch.randn(1, 2, 4, 5, 6)
        with torch.no_grad():
            full = conv(x)
            ref = F.conv3d(
                F.pad(x, (2, 0, 2, 0, 2, 0)),
                conv.block.conv.weight, conv.block.conv.bias,
            )
            self.assertLess((full - ref).abs().max().item(), 1e-5)

            state = conv.init_state(1)
            self.assertEqual(conv.padding, (2, 2, 2))
            parts = []
            position = 0
            for size in (1, 2, 3):
                parts.append(
                    conv(x[..., position:position + size], state=state)
                )
                position += size
            streamed = torch.cat(parts, dim=-1)
            self.assertEqual(state.total, 6)
            self.assertEqual(tuple(state.history.shape), (1, 2, 4, 5, 2))
            self.assertLess((streamed - full).abs().max().item(), 1e-5)

    def test_invalid_arguments_and_exports(self):
        for bad_dim in (0, 4, True, 1.5):
            with self.assertRaises(ValueError):
                CausalConv(4, 4, dim=bad_dim)
        with self.assertRaises(ValueError):
            CausalConv(4, 4, kernel_size=(3, 3), dim=1)
        with self.assertRaises(ValueError):
            CausalConv(4, 4, stride=(1, 2), dim=2, use_res=True)
        conv = CausalConv(
            4, 4, kernel_size=3, dim=2, norm=None, activation=None,
            use_res=False, dropout=0.0,
        )
        with self.assertRaises(ValueError):
            conv(torch.randn(2, 4, 8))
        with self.assertRaises(TypeError):
            conv(torch.randn(2, 4, 5, 6), state=object())
        state = conv.init_state(1)
        with self.assertRaises(ValueError):
            conv(torch.randn(2, 4, 5, 6), state=state)

        import codon.block as block
        from codon.block import conv as conv_pkg

        self.assertIs(block.CausalConv, CausalConv)
        self.assertIs(block.CausalConvState, CausalConvState)
        self.assertFalse(hasattr(block, 'CausalConv1d'))
        self.assertFalse(hasattr(block, 'CausalConv1dState'))
        self.assertTrue(hasattr(conv_pkg, 'CausalConv'))


class TestCausalConvTransposeChunk(unittest.TestCase):
    def test_chunk_equivalence_configs(self):
        torch.manual_seed(3)
        configs = [
            dict(stride=1, dilation=1, kernel_size=3, weight_norm=False),
            dict(stride=2, dilation=1, kernel_size=4, weight_norm=False),
            dict(stride=4, dilation=1, kernel_size=8, weight_norm=True),
            dict(stride=5, dilation=1, kernel_size=10, weight_norm=False),
            dict(stride=4, dilation=2, kernel_size=4, weight_norm=False),
            dict(stride=5, dilation=2, kernel_size=5, weight_norm=False),
            dict(stride=1, dilation=2, kernel_size=5, weight_norm=False),
            dict(stride=1, dilation=1, kernel_size=1, weight_norm=False),
        ]
        for cfg in configs:
            conv = CausalConvTranspose(
                4, 5, stride=cfg['stride'], kernel_size=cfg['kernel_size'],
                dilation=cfg['dilation'], groups=1, bias=True,
                weight_norm=cfg['weight_norm'],
            ).eval()
            for length in (1, 2, 7, 17):
                x = torch.randn(2, 4, length)
                with torch.no_grad():
                    expected = conv(x)
                    actual, _ = _chunked_forward(
                        conv, x, [1, 2, 3, 5, 4, 100],
                        lambda: conv.init_state(2),
                    )
                self.assertEqual(
                    expected.shape, (2, 5, length * cfg['stride'])
                )
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(
                    (actual - expected).abs().max().item(), 1e-5,
                    msg=f'cfg={cfg} length={length}',
                )

    def test_msb_style_upsample(self):
        # Matches the original research decoder: ConvTranspose1d(k=2s, s)
        # followed by cropping the trailing samples.
        torch.manual_seed(4)
        for stride in (2, 4, 5):
            conv = CausalConvTranspose(
                3, 2, stride=stride, kernel_size=2 * stride,
            ).eval()
            x = torch.randn(1, 3, 11)
            reference = torch.nn.ConvTranspose1d(
                3, 2, kernel_size=2 * stride, stride=stride, padding=0,
            ).eval()
            # copy weights
            with torch.no_grad():
                reference.weight.copy_(conv.conv.weight)
                reference.bias.copy_(conv.conv.bias)
                expected = reference(x)[..., : 11 * stride]
                actual = conv(x)
                chunked, _ = _chunked_forward(
                    conv, x, [4, 2, 5], lambda: conv.init_state(1)
                )
            self.assertTrue(torch.allclose(actual, expected, atol=1e-5))
            self.assertTrue(torch.allclose(chunked, expected, atol=1e-5))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            CausalConvTranspose(4, 4, stride=4, kernel_size=2, dilation=1)
        with self.assertRaises(ValueError):
            CausalConvTranspose(4, 4, stride=0)
        with self.assertRaises(ValueError):
            CausalConvTranspose(4, 4, stride=1, kernel_size=0)
        with self.assertRaises(ValueError):
            CausalConvTranspose(4, 4, stride=1, dilation=0)
        with self.assertRaises(ValueError):
            CausalConvTranspose(4, 4, stride=1, groups=0)
        conv = CausalConvTranspose(4, 4, stride=2)
        with self.assertRaises(ValueError):
            conv(torch.randn(2, 5, 3))
        with self.assertRaises(TypeError):
            conv(torch.randn(2, 4, 3), state=object())
        with self.assertRaises(ValueError):
            conv.init_state(0)
        state = conv.init_state(2)
        self.assertIsInstance(state, CausalConvTransposeState)
        self.assertIs(state.reset(), state)
        self.assertIs(state.to(device='cpu'), state)

    def test_state_tail_tracking(self):
        torch.manual_seed(5)
        conv = CausalConvTranspose(
            2, 3, stride=2, kernel_size=4, weight_norm=False,
        ).eval()
        self.assertEqual(conv.output_overlap, 2)
        state = conv.init_state(1)
        self.assertEqual(tuple(state.tail.shape), (1, 3, 2))
        self.assertEqual(int(torch.count_nonzero(state.tail)), 0)
        x = torch.randn(1, 2, 5)
        with torch.no_grad():
            first = conv(x[..., :2], state=state)
            self.assertEqual(state.total, 2)
            self.assertGreater(int(torch.count_nonzero(state.tail)), 0)
            empty = conv(x[..., 2:2], state=state)
            self.assertEqual(empty.shape[-1], 0)
            rest = conv(x[..., 2:], state=state)
            actual = torch.cat((first, rest), dim=-1)
            self.assertLess((actual - conv(x)).abs().max().item(), 1e-5)
        state.reset()
        self.assertEqual(state.total, 0)
        self.assertEqual(int(torch.count_nonzero(state.history)), 0)
        self.assertEqual(int(torch.count_nonzero(state.tail)), 0)
        moved = conv.init_state(1)
        self.assertIs(moved.to(device='cpu', dtype=torch.float64), moved)
        self.assertEqual(moved.tail.dtype, torch.float64)


class TestCausalConvTransposeND(unittest.TestCase):
    def test_dim2_matches_reference_and_streaming(self):
        torch.manual_seed(12)
        configs = [
            dict(stride=(2, 2), kernel_size=(4, 4), dilation=(1, 1)),
            dict(stride=(2, 3), kernel_size=(4, 6), dilation=(1, 2)),
            dict(stride=(2, 3)),
        ]
        for cfg in configs:
            conv = CausalConvTranspose(
                3, 4, dim=2, weight_norm=False, **cfg,
            ).eval()
            x = torch.randn(2, 3, 5, 7)
            with torch.no_grad():
                full = conv(x)
                ref = F.conv_transpose2d(
                    x, conv.conv.weight, conv.conv.bias,
                    stride=conv._stride, dilation=conv._dilation,
                )
                ref = ref[
                    ..., :5 * conv._stride[0], :7 * conv._stride[1]
                ]
                self.assertEqual(
                    tuple(full.shape),
                    (2, 4, 5 * conv._stride[0], 7 * conv._stride[1]),
                )
                self.assertLess((full - ref).abs().max().item(), 1e-5)

                actual, state = _chunked_forward(
                    conv, x, [2, 1, 4], lambda: conv.init_state(2),
                )
                self.assertEqual(actual.shape, full.shape)
                self.assertEqual(state.total, 7)
                self.assertLess((actual - full).abs().max().item(), 1e-5)

    def test_dim3_matches_reference_and_streaming(self):
        torch.manual_seed(13)
        conv = CausalConvTranspose(
            2, 2, stride=2, kernel_size=4, dim=3, weight_norm=False,
        ).eval()
        x = torch.randn(1, 2, 3, 4, 5)
        with torch.no_grad():
            full = conv(x)
            ref = F.conv_transpose3d(
                x, conv.conv.weight, conv.conv.bias,
                stride=(2, 2, 2), dilation=(1, 1, 1),
            )[..., :6, :8, :10]
            self.assertEqual(tuple(full.shape), (1, 2, 6, 8, 10))
            self.assertLess((full - ref).abs().max().item(), 1e-5)

            actual, state = _chunked_forward(
                conv, x, [1, 2, 2], lambda: conv.init_state(1),
            )
            self.assertEqual(state.total, 5)
            self.assertEqual(tuple(state.history.shape), (1, 2, 3, 4, 1))
            self.assertEqual(actual.shape, full.shape)
            self.assertLess((actual - full).abs().max().item(), 1e-5)

    def test_invalid_arguments_and_exports(self):
        for bad_dim in (0, 4, True, 1.5):
            with self.assertRaises(ValueError):
                CausalConvTranspose(4, 4, stride=2, dim=bad_dim)
        with self.assertRaises(ValueError):
            CausalConvTranspose(
                4, 4, stride=(4, 4), kernel_size=(2, 2), dim=2,
            )
        with self.assertRaises(ValueError):
            CausalConvTranspose(4, 4, stride=(2, 3), dim=1)
        with self.assertRaises(ValueError):
            CausalConvTranspose(
                4, 4, stride=(2, 2), kernel_size=(3,), dim=2,
            )
        conv = CausalConvTranspose(4, 4, stride=2, dim=2)
        with self.assertRaises(ValueError):
            conv(torch.randn(2, 4, 3))
        with self.assertRaises(TypeError):
            conv(torch.randn(2, 4, 5, 6), state=object())
        with self.assertRaises(ValueError):
            conv.init_state(0)
        state = conv.init_state(1)
        with self.assertRaises(ValueError):
            conv(torch.randn(2, 4, 5, 6), state=state)

        import codon.block as block
        from codon.block import conv as conv_pkg

        self.assertIs(block.CausalConvTranspose, CausalConvTranspose)
        self.assertIs(block.CausalConvTransposeState, CausalConvTransposeState)
        self.assertTrue(hasattr(conv_pkg, 'CausalConvTranspose'))
        self.assertFalse(hasattr(block, 'CausalConvTranspose1d'))
        self.assertFalse(hasattr(block, 'CausalConvTranspose1dState'))
        self.assertFalse(hasattr(conv_pkg, 'CausalConvTranspose1d'))
        self.assertFalse(hasattr(conv_pkg, 'CausalConvTranspose1dState'))


class TestResearchAudioVAEStreaming(unittest.TestCase):
    ENCODER_CONFIG = dict(
        input_channels=1, stem_channels=(8, 12), model_dim=16,
        num_layers=2, num_heads=2, swiglu_hidden=24, latent_dim=8,
        kernel_size=3, strides=(2, 4, 5), window_size=4,
    )
    DECODER_CONFIG = dict(
        latent_dim=8, model_dim=12, up_channels=(12, 8, 6),
        num_res_blocks=(1, 1, 1), strides=(5, 4, 2), kernel_size=3,
        final_kernel_size=3, output_channels=1, final_bias=False,
    )

    def test_parameter_formulas_match_modules(self):
        encoder = CausalAudioVAEEncoder(**self.ENCODER_CONFIG)
        decoder = CausalAudioVAEDecoder(**self.DECODER_CONFIG)
        self.assertEqual(
            count_parameters(encoder),
            encoder_param_count(
                **{**self.ENCODER_CONFIG, 'latent_dim': 8}
            ),
        )
        self.assertEqual(
            count_parameters(decoder),
            decoder_param_count(**self.DECODER_CONFIG),
        )

    def test_full_vs_streaming_encode_decode_forward(self):
        torch.manual_seed(5)
        model = CausalAudioVAE(
            self.ENCODER_CONFIG, self.DECODER_CONFIG
        ).eval()
        audio = torch.randn(2, 1, 320 * 3 + 37)
        with torch.no_grad():
            full_latent = model.encode(audio)
            state = model.init_state(2)
            chunks = [1, 7, 50, 100, 200, 300, 450, 600]
            position = 0
            index = 0
            latent_parts = []
            while position < audio.shape[-1]:
                end = min(
                    audio.shape[-1], position + chunks[index % len(chunks)]
                )
                index += 1
                latent_parts.append(
                    model.encode_chunk(audio[..., position:end], state.encoder)
                )
                position = end
            streamed_latent = torch.cat(latent_parts, dim=-1)
            self.assertEqual(streamed_latent.shape, full_latent.shape)
            self.assertLess(
                (streamed_latent - full_latent).abs().max().item(), 1e-5
            )

            latent = torch.randn(2, 8, 17)
            full_wave = model.decode(latent)
            positions = [1, 4, 2, 7, 3, 50]
            position = 0
            index = 0
            wave_parts = []
            while position < latent.shape[-1]:
                end = min(
                    latent.shape[-1], position + positions[index % len(positions)]
                )
                index += 1
                wave_parts.append(
                    model.decode_chunk(latent[..., position:end], state.decoder)
                )
                position = end
            streamed_wave = torch.cat(wave_parts, dim=-1)
            self.assertEqual(streamed_wave.shape, full_wave.shape)
            self.assertLess(
                (streamed_wave - full_wave).abs().max().item(), 1e-5
            )

            audio2 = torch.randn(2, 1, 320 * 2)
            full_recon = model(audio2)
            state = model.init_state(2)
            parts = []
            raw_chunks = [100, 37, 213, 290, 200]
            position = 0
            index = 0
            while position < audio2.shape[-1]:
                end = min(
                    audio2.shape[-1], position + raw_chunks[index % len(raw_chunks)]
                )
                index += 1
                parts.append(
                    model.forward_chunk(audio2[..., position:end], state)
                )
                position = end
            streamed_recon = torch.cat(parts, dim=-1)
            self.assertEqual(streamed_recon.shape, full_recon.shape)
            self.assertLess(
                (streamed_recon - full_recon).abs().max().item(), 1e-5
            )

    def test_state_reset_and_mismatch_errors(self):
        torch.manual_seed(6)
        model = CausalAudioVAE(
            self.ENCODER_CONFIG, self.DECODER_CONFIG
        ).eval()
        state = model.init_state(2)
        self.assertIsInstance(state.encoder, CausalAudioEncoderState)
        self.assertIs(state.reset(), state)
        x = torch.randn(2, 1, 160)
        with torch.no_grad():
            first = model.forward_chunk(x, state)
            state.reset()
            second = model.forward_chunk(x, state)
        self.assertTrue(torch.allclose(first, second, atol=1e-6))
        with self.assertRaises(TypeError):
            model.encode_chunk(x, object())
        with self.assertRaises(TypeError):
            model.forward_chunk(x, object())
        small_state = CausalAudioVAEEncoder(
            **{**self.ENCODER_CONFIG, 'num_layers': 1}
        ).init_state(2)
        with self.assertRaises(ValueError):
            model.encode_chunk(x, small_state)
        wrong_batch_state = model.encoder.init_state(1)
        with self.assertRaises(ValueError):
            model.encode(x, state=wrong_batch_state)
        with torch.no_grad():
            reference = model.encode(x)
            state.encoder.to(dtype=torch.float64)
            state.reset()
            self.assertTrue(
                torch.allclose(model.encode(x), reference, atol=1e-6)
            )
        self.assertIs(state.encoder.to(device='cpu'), state.encoder)
        self.assertIs(state.decoder.to(device='cpu'), state.decoder)


if __name__ == '__main__':
    unittest.main()
