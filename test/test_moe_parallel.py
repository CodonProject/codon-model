import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from codon.block.moe import MoE
from codon.exp.block.moe import ParallelMoE, ParallelExpert


def _disable_dropout(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0


def _build(model_dim=16, top_k=2, num_experts=8, num_shared=1, use_gate=False, seed=0):
    torch.manual_seed(seed)
    moe = MoE(
        model_dim=model_dim,
        top_k=top_k,
        num_experts=num_experts,
        num_shared_experts=num_shared,
        use_aux_loss=True,
        use_gate=use_gate,
    )
    _disable_dropout(moe)
    par = ParallelMoE.from_moe(moe)
    return moe, par


class TestParallelMoEEquivalence(unittest.TestCase):
    def test_plain_matches_loop(self):
        moe, par = _build()
        moe.eval(), par.eval()
        x = torch.randn(2, 37, 16)
        with torch.no_grad():
            ref = moe(x).output
            out = par(x).output
        self.assertEqual(out.shape, (2, 37, 16))
        self.assertLess((ref - out).abs().max().item(), 1e-6)

    def test_gated_matches_loop(self):
        moe, par = _build(use_gate=True, seed=1)
        moe.eval(), par.eval()
        x = torch.randn(3, 19, 16)
        with torch.no_grad():
            ref = moe(x).output
            out = par(x).output
        self.assertLess((ref - out).abs().max().item(), 1e-6)

    def test_aux_loss_matches(self):
        moe, par = _build(seed=2)
        moe.train(), par.train()
        x = torch.randn(2, 23, 16)
        ref = moe(x)
        out = par(x)
        self.assertLess((ref.output - out.output).abs().max().item(), 1e-6)
        self.assertIsNotNone(out.aux_loss)
        self.assertLess((ref.aux_loss - out.aux_loss).abs().item(), 1e-6)

    def test_aux_loss_none_in_eval(self):
        _, par = _build(seed=3)
        par.eval()
        out = par(torch.randn(2, 7, 16))
        self.assertIsNone(out.aux_loss)

    def test_chunked_matches_unchunked(self):
        moe, par = _build(seed=4)
        chunked = ParallelMoE.from_moe(moe, chunk_size=7)
        moe.eval(), par.eval(), chunked.eval()
        x = torch.randn(2, 37, 16)
        with torch.no_grad():
            ref = moe(x).output
            full = par(x).output
            part = chunked(x).output
        self.assertLess((ref - full).abs().max().item(), 1e-6)
        self.assertLess((ref - part).abs().max().item(), 1e-6)

    def test_capacity_factor_without_drop_matches(self):
        moe, _ = _build(seed=5)
        # 4x capacity far exceeds any batch's per-expert load, i.e. equivalent to dropless
        cap = ParallelMoE.from_moe(moe, capacity_factor=4.0)
        moe.eval(), cap.eval()
        x = torch.randn(2, 37, 16)
        with torch.no_grad():
            ref = moe(x).output
            out = cap(x).output
        self.assertLess((ref - out).abs().max().item(), 1e-6)

    def test_recompute_matches_forward_and_grads(self):
        moe, _ = _build(seed=6)
        rec = ParallelMoE.from_moe(moe, recompute=True)
        rec.train()
        x = torch.randn(2, 37, 16)
        out = rec(x).output
        out.sum().backward()
        grad = rec.parallel_experts.weight1.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

        # Forward matches the source MoE (dropout is zeroed in train mode)
        ref = moe.train()(x).output
        self.assertLess((ref.detach() - out.detach()).abs().max().item(), 1e-6)

    def test_skewed_routing_dropless(self):
        # Every token routes to the same expert: dropless capacity must equal that expert's real load
        moe, par = _build(top_k=1, seed=7)
        moe.eval(), par.eval()
        with torch.no_grad():
            moe.gate.weight.zero_()
            moe.gate.weight[3].fill_(1.0)
            par.gate.weight.copy_(moe.gate.weight)
        x = torch.randn(1, 41, 16)
        with torch.no_grad():
            ref = moe(x).output
            out = par(x).output
        self.assertLess((ref - out).abs().max().item(), 1e-6)

    def test_param_counts_match_source_moe(self):
        moe, par = _build(seed=8)
        self.assertEqual(par.count_params(), moe.count_params())
        self.assertEqual(par.count_params(active_only=True), moe.count_params(active_only=True))
        self.assertEqual(par.info.total_count, moe.info.total_count)
        self.assertEqual(par.info.active_count, moe.info.active_count)

    def test_bfloat16_forward(self):
        moe, _ = _build(seed=9)
        par = ParallelMoE.from_moe(moe).to(dtype=torch.bfloat16)
        par.eval()
        x = torch.randn(2, 11, 16, dtype=torch.bfloat16)
        with torch.no_grad():
            out = par(x).output
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out.float()).all())

    def test_hidden_features_override(self):
        torch.manual_seed(10)
        par = ParallelMoE(model_dim=16, top_k=2, num_experts=4, hidden_features=8)
        self.assertEqual(par.parallel_experts.weight1.shape, (4, 16, 8))
        out = par(torch.randn(2, 5, 16))
        self.assertEqual(out.output.shape, (2, 5, 16))


class TestParallelExpert(unittest.TestCase):
    def test_matches_mlp_experts(self):
        torch.manual_seed(11)
        dim, hidden, num = 12, 20, 3
        pe = ParallelExpert(num, dim, hidden, dim, use_gate=False, bias=True)
        linears = []
        for i in range(num):
            fc1 = nn.Linear(dim, hidden)
            fc2 = nn.Linear(hidden, dim)
            with torch.no_grad():
                fc1.weight.copy_(pe.weight1[i].T)
                fc1.bias.copy_(pe.bias1[i])
                fc2.weight.copy_(pe.weight2[i].T)
                fc2.bias.copy_(pe.bias2[i])
            linears.append((fc1, fc2))
        x = torch.randn(num, 4, dim)
        with torch.no_grad():
            ref = torch.stack([
                fc2(torch.nn.functional.silu(fc1(x[i]))) for i, (fc1, fc2) in enumerate(linears)
            ], dim=0)
            out = pe(x)
        self.assertLess((ref - out).abs().max().item(), 1e-5)

    def test_gated_layout(self):
        pe = ParallelExpert(2, 6, 5, 6, use_gate=True, bias=False)
        self.assertEqual(pe.weight1.shape, (2, 6, 10))
        self.assertIsNone(pe.bias1)
        out = pe(torch.randn(2, 4, 6))
        self.assertEqual(out.shape, (2, 4, 6))


if __name__ == '__main__':
    unittest.main()
