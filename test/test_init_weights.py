import unittest

import torch
import torch.nn as nn

from codon.base import BasicModel


class TinyModel(BasicModel):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8, 4, padding_idx=0)
        self.linear = nn.Linear(4, 3)
        self.conv = nn.Conv1d(2, 2, kernel_size=1)
        self.norm = nn.LayerNorm(4)
        self.init_weights()


class TinyTiedModel(BasicModel):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8, 4)
        self.head = nn.Linear(4, 8, bias=False)
        self.tie_weights('emb', 'head')
        self.init_weights()


class TestInitWeights(unittest.TestCase):
    def test_standard_leaf_modules(self):
        model = TinyModel()
        self.assertEqual(torch.count_nonzero(model.emb.weight[0]).item(), 0)
        self.assertTrue(torch.all(model.linear.bias == 0).item())
        self.assertTrue(torch.all(model.conv.bias == 0).item())
        self.assertGreater(torch.count_nonzero(model.conv.weight).item(), 0)
        self.assertGreater(torch.count_nonzero(model.linear.weight).item(), 0)
        # normalization parameters keep their constructor defaults
        self.assertTrue(torch.all(model.norm.weight == 1).item())
        self.assertTrue(torch.all(model.norm.bias == 0).item())

    def test_zero_std_zeros_weights(self):
        model = TinyModel()
        model.init_weights(std=0)
        self.assertEqual(torch.count_nonzero(model.linear.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(model.emb.weight).item(), 0)

    def test_negative_std_rejected(self):
        model = TinyModel()
        with self.assertRaises(ValueError):
            model.init_weights(std=-0.01)

    def test_tied_weights_stay_tied(self):
        model = TinyTiedModel()
        self.assertIs(model.emb.weight, model.head.weight)
        self.assertGreater(torch.count_nonzero(model.emb.weight).item(), 0)


if __name__ == '__main__':
    unittest.main()
