'''
`codon/block/moe.py::MoE` 的路由实现测试。

重点：sorted-bucketing 版本（按专家号稳定排序、逐专家连续切片、末端一次 index_add_）
必须与「逐专家 torch.where 找下标」的经典实现数学等价，且 aux loss / 梯度 / 各种
top_k、专家数、shared 组合都不变。
'''
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from codon.block.mlp import MLP
from codon.block.moe import Expert, MoE


def _legacy_forward(moe: MoE, x: torch.Tensor) -> torch.Tensor:
    '''改造前的实现（逐专家 torch.where），作为参考。'''
    original_shape = x.shape
    x_flat = x.reshape(-1, moe.model_dim)
    dtype = x_flat.dtype

    shared_output = torch.zeros_like(x_flat)
    if moe.shared_experts is not None:
        for expert in moe.shared_experts:
            shared_output = shared_output + expert(x_flat).to(dtype)

    routing_probs = F.softmax(moe.gate(x_flat), dim=-1)
    topk_weights, topk_indices = torch.topk(routing_probs, moe.top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    routed = torch.zeros_like(x_flat, dtype=dtype)
    for i, expert in enumerate(moe.experts):
        batch_idx, nth_choice = torch.where(topk_indices == i)
        if batch_idx.numel() == 0:
            continue
        out = expert(x_flat[batch_idx]).to(dtype)
        weight = topk_weights[batch_idx, nth_choice].to(dtype).unsqueeze(-1)
        routed.index_add_(0, batch_idx, out * weight)
    return (routed + shared_output).reshape(original_shape)


def _build(model_dim=32, top_k=2, num_experts=4, num_shared=1, use_gate=True,
           hidden_features=None, use_aux_loss=True, seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    moe = MoE(
        model_dim=model_dim,
        top_k=top_k,
        num_experts=num_experts,
        num_shared_experts=num_shared,
        use_aux_loss=use_aux_loss,
        use_gate=use_gate,
        hidden_features=hidden_features,
    ).to(dtype)
    for m in moe.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    return moe


class TestMoEEquivalence(unittest.TestCase):
    def test_matches_legacy_routing_fp32(self):
        for use_gate in (True, False):
            for top_k in (1, 2, 4):
                moe = _build(use_gate=use_gate, top_k=top_k, seed=top_k)
                moe.eval()
                for shape in ((1, 7), (2, 37), (3, 64)):
                    x = torch.randn(*shape, moe.model_dim)
                    with torch.no_grad():
                        new = moe(x).output
                        ref = _legacy_forward(moe, x)
                    self.assertLessEqual((new - ref).abs().max().item(), 1e-6)

    def test_matches_legacy_routing_bf16(self):
        moe = _build(dtype=torch.bfloat16, seed=3)
        moe.eval()
        x = torch.randn(2, 64, moe.model_dim, dtype=torch.bfloat16)
        with torch.no_grad():
            new = moe(x).output.float()
            ref = _legacy_forward(moe, x).float()
        # bf16 输出本身的量化步长就是 ~4e-3（|输出| ~0.5）
        self.assertLessEqual((new - ref).abs().max().item(), 1e-2)

    def test_no_shared_experts(self):
        moe = _build(num_shared=0, seed=4)
        moe.eval()
        x = torch.randn(2, 33, moe.model_dim)
        with torch.no_grad():
            self.assertLessEqual(
                (moe(x).output - _legacy_forward(moe, x)).abs().max().item(), 1e-6)

    def test_top_k_equals_num_experts(self):
        moe = _build(top_k=4, num_experts=4, seed=5)
        moe.eval()
        x = torch.randn(2, 19, moe.model_dim)
        with torch.no_grad():
            out = moe(x).output
            ref = _legacy_forward(moe, x)
        self.assertLessEqual((out - ref).abs().max().item(), 1e-6)

        # 全部专家都被用到时，等价于「每个 token 的 top_k 权重 × 对应专家输出」之和
        x_flat = x.reshape(-1, moe.model_dim)
        probs = F.softmax(moe.gate(x_flat), dim=-1)
        weights, idx = torch.topk(probs, 4, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        with torch.no_grad():
            outs = torch.stack([e(x_flat) for e in moe.experts], dim=1)   # [T, E, D]
            picked = outs.gather(1, idx.unsqueeze(-1).expand(-1, -1, outs.shape[-1]))
            manual = (picked * weights.unsqueeze(-1)).sum(1)
            if moe.shared_experts is not None:
                for e in moe.shared_experts:
                    manual = manual + e(x_flat)
        self.assertLessEqual((out - manual.reshape(x.shape)).abs().max().item(), 1e-5)

    def test_single_token(self):
        moe = _build(seed=6)
        moe.eval()
        x = torch.randn(1, 1, moe.model_dim)
        with torch.no_grad():
            self.assertLessEqual(
                (moe(x).output - _legacy_forward(moe, x)).abs().max().item(), 1e-6)


class TestMoEUnchanged(unittest.TestCase):
    def test_aux_loss_matches_reference(self):
        moe = _build(seed=7)
        moe.train()
        x = torch.randn(2, 23, moe.model_dim)
        out = moe(x)

        probs = F.softmax(moe.gate(x.reshape(-1, moe.model_dim)), dim=-1)
        _, idx = torch.topk(probs, moe.top_k, dim=-1)
        mask = torch.zeros_like(probs).scatter_(1, idx, 1.0)
        ref = moe.num_experts * (probs.mean(0) * mask.mean(0)).sum()
        self.assertIsNotNone(out.aux_loss)
        self.assertLessEqual((out.aux_loss - ref).abs().item(), 1e-6)

    def test_eval_mode_has_no_aux_loss(self):
        moe = _build(seed=8)
        moe.eval()
        with torch.no_grad():
            self.assertIsNone(moe(torch.randn(1, 5, moe.model_dim)).aux_loss)

    def test_gradients_flow(self):
        moe = _build(seed=9)
        moe.train()
        x = torch.randn(2, 40, moe.model_dim, requires_grad=True)
        out = moe(x)
        loss = out.output.square().mean() + out.aux_loss
        loss.backward()

        self.assertIsNotNone(moe.gate.weight.grad)
        for expert in moe.experts:
            self.assertIsNotNone(expert.down_proj.weight.grad)
            self.assertTrue(torch.isfinite(expert.down_proj.weight.grad).all())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_state_dict_roundtrip(self):
        a = _build(seed=10)
        b = _build(seed=11)
        with torch.no_grad():
            for p in b.parameters():
                p.zero_()
        b.load_state_dict(a.state_dict())
        a.eval(), b.eval()
        x = torch.randn(2, 17, a.model_dim)
        with torch.no_grad():
            self.assertLessEqual((a(x).output - b(x).output).abs().max().item(), 0.0)


class TestExpertForward(unittest.TestCase):
    def test_gated_mlp_fused_projection_matches(self):
        torch.manual_seed(0)
        for bias in (True, False):
            expert = Expert(32, 64, 32, use_gate=True)
            if not bias:
                expert = Expert(32, 64, 32, use_gate=True)
                expert.gate_proj.bias = None
                expert.up_proj.bias = None
                expert.down_proj.bias = None
            expert.eval()
            x = torch.randn(5, 32)
            with torch.no_grad():
                ref = expert(x)
                got = MoE._expert_forward(expert, x)
            self.assertLessEqual((ref - got).abs().max().item(), 1e-5)

    def test_plain_mlp_falls_back(self):
        torch.manual_seed(1)
        expert = Expert(32, 64, 32, use_gate=False)
        expert.eval()
        x = torch.randn(5, 32)
        with torch.no_grad():
            self.assertLessEqual(
                (expert(x) - MoE._expert_forward(expert, x)).abs().max().item(), 0.0)

    def test_swiglu_falls_back(self):
        mlp = MLP.SwiGLU(in_features=32, hidden_features=64, out_features=32)
        mlp.eval()
        x = torch.randn(5, 32)
        with torch.no_grad():
            self.assertLessEqual(
                (mlp(x) - MoE._expert_forward(mlp, x)).abs().max().item(), 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
