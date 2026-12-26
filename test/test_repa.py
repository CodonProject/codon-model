import unittest

import torch
import torch.nn.functional as F

from codon.impl import DiT
from codon.loss.base import LossOutput, build_loss
from codon.loss.repa import REPALoss, REPAProjector, repa_loss


class TestREPALoss(unittest.TestCase):
    def test_repa_loss_negative_cosine(self):
        h = torch.randn(2, 5, 8, dtype=torch.float64)
        z = torch.randn(2, 5, 8, dtype=torch.float64)
        expected = -(F.normalize(h, dim=-1) * F.normalize(z, dim=-1)).sum(dim=-1).mean()
        loss = repa_loss(h, z)
        self.assertEqual(loss.shape, ())
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)

        same = torch.randn(3, 4)
        self.assertAlmostEqual(repa_loss(same, same).item(), -1.0, places=6)
        self.assertAlmostEqual(repa_loss(same, -same).item(), 1.0, places=6)
        self.assertAlmostEqual(repa_loss(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])).item(), 0.0, places=6)

    def test_repa_loss_target_is_detached(self):
        h = torch.randn(2, 4, 8, requires_grad=True)
        z = torch.randn(2, 4, 8, requires_grad=True)
        loss = repa_loss(h, z)
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertIsNone(z.grad)

    def test_repa_loss_low_precision_is_finite(self):
        h = torch.randn(2, 4, 8, dtype=torch.bfloat16)
        z = torch.randn(2, 4, 8, dtype=torch.bfloat16)
        loss = repa_loss(h, z)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.dtype, torch.float32)

    def test_repa_loss_validation(self):
        with self.assertRaises(ValueError):
            repa_loss(torch.randn(2, 4, 8), torch.randn(2, 6, 8))
        with self.assertRaises(ValueError):
            repa_loss(torch.randn(2, 4, 8), torch.randn(2, 4, 16))
        with self.assertRaises(TypeError):
            repa_loss(torch.ones(2, 4, dtype=torch.long), torch.ones(2, 4))

    def test_projector_shape_and_gradients(self):
        projector = REPAProjector(hidden_size=16, z_dim=8, projector_dim=32)
        x = torch.randn(2, 5, 16, requires_grad=True)
        y = projector(x)
        self.assertEqual(y.shape, (2, 5, 8))
        y.sum().backward()
        self.assertIsNotNone(x.grad)
        for name, p in projector.named_parameters():
            self.assertIsNotNone(p.grad, name)

    def test_repa_loss_module_registered_and_computes(self):
        module = build_loss('repa', hidden_size=16, z_dim=8, projector_dim=32)
        self.assertIsInstance(module, REPALoss)
        hidden = torch.randn(2, 5, 16, requires_grad=True)
        target = torch.randn(2, 5, 8)
        out = module(hidden, target)
        self.assertIsInstance(out, LossOutput)
        self.assertEqual(out.loss.shape, ())
        expected = repa_loss(module.projector(hidden), target)
        self.assertAlmostEqual(out.loss.item(), expected.item(), places=6)
        out.loss.backward()
        self.assertIsNotNone(hidden.grad)

    def test_repa_loss_module_validation(self):
        module = REPALoss(hidden_size=16, z_dim=8, projector_dim=32)
        with self.assertRaises(ValueError):
            module(torch.randn(2, 5, 12), torch.randn(2, 5, 8))
        with self.assertRaises(ValueError):
            module(torch.randn(2, 5, 16), torch.randn(2, 6, 8))
        with self.assertRaises(ValueError):
            module(torch.randn(2, 5, 16), torch.randn(2, 5, 4))


class TestDiTIntermediateFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = DiT(
            hidden_size=32,
            depth=4,
            num_heads=4,
            in_channels=3,
            out_channels=3,
            input_dim=2,
            patch_size=4,
            dropout=0.0,
            attn_dropout=0.0,
        )
        cls.model.eval()

    def test_default_forward_unchanged(self):
        x = torch.randn(1, 3, 8, 8)
        t = torch.tensor([0.5])
        with torch.no_grad():
            out = self.model(x, t)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, 3, 8, 8))

    def test_single_and_multiple_hidden_layers(self):
        x = torch.randn(2, 3, 12, 8)
        t = torch.tensor([0.25, 0.75])
        with torch.no_grad():
            base = self.model(x, t)
            out, hidden = self.model(x, t, hidden_layer_indices=2)
            out_multi, hidden_list = self.model(x, t, hidden_layer_indices=[4, 1])
            _, hidden_4 = self.model(x, t, hidden_layer_indices=4)
            _, hidden_1 = self.model(x, t, hidden_layer_indices=1)
        self.assertTrue(torch.allclose(out, base))
        self.assertTrue(torch.allclose(out_multi, base))
        # 12x8 with patch size 4 -> 3x2 = 6 tokens.
        self.assertEqual(hidden.shape, (2, 6, 32))
        self.assertEqual(len(hidden_list), 2)
        self.assertTrue(torch.allclose(hidden_list[0], hidden_4))
        self.assertTrue(torch.allclose(hidden_list[1], hidden_1))

    def test_hidden_layers_for_audio(self):
        torch.manual_seed(1)
        model = DiT(
            hidden_size=16,
            depth=2,
            num_heads=2,
            in_channels=1,
            out_channels=1,
            input_dim=1,
            patch_size=4,
            time_scale=1.0,
        )
        x = torch.randn(1, 1, 10)
        t = torch.tensor([0.1])
        out, hidden = model(x, t, hidden_layer_indices=1)
        self.assertEqual(out.shape, (1, 1, 10))
        self.assertEqual(hidden.shape, (1, 3, 16))

    def test_invalid_hidden_layer_indices(self):
        x = torch.randn(1, 3, 8, 8)
        t = torch.tensor([0.5])
        with self.assertRaises(ValueError):
            self.model(x, t, hidden_layer_indices=0)
        with self.assertRaises(ValueError):
            self.model(x, t, hidden_layer_indices=5)
        with self.assertRaises(TypeError):
            self.model(x, t, hidden_layer_indices=True)
        with self.assertRaises(TypeError):
            self.model(x, t, hidden_layer_indices='2')
        with self.assertRaises(TypeError):
            self.model(x, t, hidden_layer_indices=[1, 2.0])

    def test_repa_loss_on_intermediate_features(self):
        torch.manual_seed(2)
        model = DiT(
            hidden_size=16,
            depth=2,
            num_heads=2,
            in_channels=3,
            out_channels=3,
            input_dim=2,
            patch_size=4,
        )
        x = torch.randn(2, 3, 8, 8)
        t = torch.tensor([0.3, 0.7])
        out, hidden = model(x, t, hidden_layer_indices=1)
        repa = REPALoss(hidden_size=16, z_dim=8, projector_dim=16)
        target = torch.randn(2, 4, 8)
        loss_out = repa(hidden, target)
        total = out.square().mean() + 0.5 * loss_out.loss
        total.backward()
        self.assertTrue(torch.isfinite(total))
        for name, p in list(model.named_parameters())[:3]:
            self.assertIsNotNone(p.grad, name)
        for name, p in repa.projector.named_parameters():
            self.assertIsNotNone(p.grad, name)


if __name__ == '__main__':
    unittest.main()
