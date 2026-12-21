'''
Routing-implementation tests for `codon/block/moe.py::MoE`.

Focus: the sorted-bucketing version (stable sort by expert id, contiguous per-expert slices, one index_add_ at the end)
must be mathematically equivalent to the classic per-expert torch.where lookup, and the aux loss / gradients / every
top_k, expert-count and shared combination must be unchanged.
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
    '''The pre-refactor implementation (per-expert torch.where) used as the reference.'''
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
        # The bf16 quantisation step for this output is itself ~4e-3 (|output| ~0.5)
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

        # With every expert used, this equals the sum of top_k weight x matching expert output per token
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


class TestGroupedFastPath(unittest.TestCase):
    '''`torch._grouped_mm` fast path: mathematically equal to the per-expert loop, cache invalidation and switches honoured.'''

    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest('the grouped fast path is only enabled on CUDA with bf16/fp16')
        self.dev, self.dt = 'cuda', torch.bfloat16

    def _moe(self, **kwargs):
        torch.manual_seed(0)
        return _build(dtype=self.dt, **kwargs).to(self.dev).eval()

    def test_grouped_matches_loop(self):
        moe = self._moe(model_dim=64, hidden_features=128, num_experts=8)
        for t in (64, 256, 512):
            x = torch.randn(t, 64, device=self.dev, dtype=self.dt)
            with torch.no_grad():
                moe.grouped_gemm = True
                fast = moe(x).output
                moe.grouped_gemm = False
                slow = moe(x).output
                moe.grouped_gemm = True
            diff = (fast.float() - slow.float()).abs().max().item()
            cos = F.cosine_similarity(fast.float().flatten(), slow.float().flatten(), dim=0)
            self.assertLessEqual(diff, 2e-2)
            self.assertGreater(cos.item(), 0.999)

    def test_grouped_respects_max_tokens(self):
        moe = self._moe(model_dim=64, hidden_features=128, num_experts=8)
        self.assertEqual(moe.grouped_max_tokens, 1024)
        x = torch.randn(2048, 64, device=self.dev, dtype=self.dt)
        with torch.no_grad():
            ref = moe(x).output
        # Above the threshold it must use the loop (lower the threshold to verify both paths agree)
        moe.grouped_max_tokens = 64
        with torch.no_grad():
            got = moe(x).output
        self.assertLessEqual((ref.float() - got.float()).abs().max().item(), 2e-2)

    def test_disabled_falls_back(self):
        moe = self._moe(model_dim=64, hidden_features=128, num_experts=8)
        moe.grouped_gemm = False
        self.assertIsNone(moe._expert_weight_stacks())
        x = torch.randn(128, 64, device=self.dev, dtype=self.dt)
        with torch.no_grad():
            self.assertTrue(torch.isfinite(moe(x).output).all())

    def test_stack_cache_reuse_and_invalidation(self):
        '''The stacks are zero-copy views of persistent shared storage: mutation is visible in place.'''
        moe = self._moe(model_dim=64, hidden_features=128, num_experts=8)
        first = moe._expert_weight_stacks()
        self.assertIs(first, moe._expert_weight_stacks())
        self.assertEqual(tuple(first[0].shape), (8, 64, 256))
        self.assertEqual(tuple(first[1].shape), (8, 128, 64))
        self.assertIsNotNone(first[2])                      # Expert carries a bias by default
        with torch.no_grad():
            moe.experts[0].gate_proj.weight.add_(1e-3)      # in-place leaf update
        second = moe._expert_weight_stacks()
        self.assertIs(second, first)                        # same views, no rebuild
        # ...and the shared storage already reflects the updated leaf weight
        expected = moe.experts[0].gate_proj.weight.detach()
        self.assertEqual((first[0][0, :, :128].T - expected).abs().max().item(), 0.0)

    def test_grad_path_uses_grouped_by_default(self):
        '''Train mode also uses grouped by default: `torch._grouped_mm` has autograd (bit-exact in fp32).'''
        moe = self._moe(model_dim=64, hidden_features=128, num_experts=8)
        moe.grouped_train = True
        x = torch.randn(64, 64, device=self.dev, dtype=self.dt)
        moe.zero_grad(set_to_none=True)
        out = moe(x).output
        (out.float() * torch.randn_like(out.float())).sum().backward()
        self.assertIsNone(moe._stack_cache)                  # no caching in train (gradients go to the real weights)
        self.assertIsNotNone(moe.experts[0].gate_proj.weight.grad)
        self.assertTrue(torch.isfinite(moe.experts[0].gate_proj.weight.grad).all())

    def test_grouped_train_matches_loop_exactly(self):
        '''fp32 + all-expert routing: the forward and per-parameter gradients of grouped and loop are bit-exact.'''
        if not torch.cuda.is_available():
            self.skipTest('grouped is only enabled on CUDA')
        ref = _build(model_dim=64, top_k=4, num_experts=4, hidden_features=128,
                     dtype=torch.float32).cuda().train()
        grp = _build(model_dim=64, top_k=4, num_experts=4, hidden_features=128,
                     dtype=torch.float32).cuda().train()
        grp.load_state_dict(ref.state_dict())
        ref.grouped_train, grp.grouped_train = False, True
        torch.manual_seed(1)
        x = torch.randn(37, 64, device='cuda')
        up = torch.randn(37, 64, device='cuda')
        outs = []
        for moe in (ref, grp):
            moe.zero_grad(set_to_none=True)
            out = moe(x).output
            (out * up).sum().backward()
            outs.append((out.detach().clone(),
                         {n: p.grad.detach().clone() for n, p in moe.named_parameters()
                          if p.grad is not None}))
        (o_ref, g_ref), (o_grp, g_grp) = outs
        # In fp32 the two paths differ only in GEMM M-dim tiling -> 1 ULP level (measured <3e-8)
        self.assertLessEqual((o_grp - o_ref).abs().max().item(), 1e-6)
        self.assertEqual(set(g_ref), set(g_grp))
        for name, grad in g_ref.items():
            scale = max(grad.abs().max().item(), 1e-6)
            self.assertLessEqual((g_grp[name] - grad).abs().max().item() / scale, 1e-5, name)

    def test_grouped_train_token_limit(self):
        '''Training within `grouped_train_max_tokens` uses grouped and falls back to the loop beyond it.'''
        moe = self._moe(model_dim=64, hidden_features=128, num_experts=8, top_k=2)
        self.assertEqual(moe.grouped_train_max_tokens, 1024)
        moe.train()
        calls = []
        original = moe._expert_weight_stacks

        def counting(keep_graph=False):
            calls.append(keep_graph)
            return original(keep_graph=keep_graph)

        moe._expert_weight_stacks = counting
        x = torch.randn(16, 64, device=self.dev, dtype=self.dt, requires_grad=True)
        moe.grouped_train_max_tokens = 32
        moe.zero_grad(set_to_none=True)
        moe(x).output.float().mean().backward()
        self.assertEqual(calls, [True])                      # grouped, and the keep_graph variant
        self.assertIsNone(moe._stack_cache)                  # train writes no cache

        calls.clear()
        moe.grouped_train_max_tokens = 8
        moe.zero_grad(set_to_none=True)
        moe(x).output.float().mean().backward()
        self.assertEqual(calls, [])                          # above the threshold: falls back to the loop
        self.assertIsNotNone(x.grad)

    def test_grouped_train_can_be_disabled(self):
        moe = self._moe(model_dim=64, hidden_features=128, num_experts=8, top_k=2)
        moe.grouped_train = False
        moe.train()
        calls = []
        original = moe._expert_weight_stacks

        def counting(keep_graph=False):
            calls.append(keep_graph)
            return original(keep_graph=keep_graph)

        moe._expert_weight_stacks = counting
        x = torch.randn(16, 64, device=self.dev, dtype=self.dt, requires_grad=True)
        moe(x).output.float().mean().backward()
        self.assertEqual(calls, [])
        self.assertIsNotNone(x.grad)


class TestMoEChunkAndRecompute(unittest.TestCase):
    '''`chunk_size` / `recompute` bound routed-expert activation memory without changing the math.'''

    def _pair(self, **kw):
        ref = _build(model_dim=32, top_k=2, num_experts=4, num_shared=1, hidden_features=64, seed=0).train()
        other = _build(model_dim=32, top_k=2, num_experts=4, num_shared=1, hidden_features=64, seed=0).train()
        other.load_state_dict(ref.state_dict())
        ref.grouped_gemm = other.grouped_gemm = False      # CPU fp32: exercise the per-expert loop path
        for name, value in kw.items():
            setattr(other, name, value)
        return ref, other

    def _run(self, moe, x, up):
        moe.zero_grad(set_to_none=True)
        out = moe(x).output
        (out * up).sum().backward()
        return (out.detach().clone(),
                {n: p.grad.detach().clone() for n, p in moe.named_parameters() if p.grad is not None})

    def test_chunk_size_matches_unchunked(self):
        ref, chunked = self._pair(chunk_size=7)
        torch.manual_seed(1)
        x = torch.randn(3, 11, 32)                         # 33 tokens -> chunks 7/7/7/7/5
        up = torch.randn(3, 11, 32)
        out_ref, grad_ref = self._run(ref, x, up)
        out_chunk, grad_chunk = self._run(chunked, x, up)
        self.assertLessEqual((out_chunk - out_ref).abs().max().item(), 1e-5)
        self.assertEqual(set(grad_ref), set(grad_chunk))
        for name, grad in grad_ref.items():
            scale = max(grad.abs().max().item(), 1e-6)
            self.assertLessEqual((grad_chunk[name] - grad).abs().max().item() / scale, 1e-5, name)

    def test_chunk_size_eval_matches_unchunked(self):
        ref, chunked = self._pair(chunk_size=7)
        ref.eval(), chunked.eval()
        torch.manual_seed(2)
        x = torch.randn(2, 13, 32)
        with torch.no_grad():
            a = ref(x).output
            b = chunked(x).output
        self.assertLessEqual((a - b).abs().max().item(), 1e-5)

    def test_recompute_matches_no_recompute_and_recomputes(self):
        ref, re = self._pair(chunk_size=8, recompute=True)
        calls = []
        original = re._routed_weighted_forward

        def counting(*args, **kwargs):
            calls.append(args[0].shape[0])
            return original(*args, **kwargs)

        re._routed_weighted_forward = counting
        torch.manual_seed(3)
        x = torch.randn(2, 10, 32)                         # 20 tokens -> chunks 8/8/4
        up = torch.randn(2, 10, 32)
        out_ref, grad_ref = self._run(ref, x, up)
        out_re, grad_re = self._run(re, x, up)
        # forward ran each chunk once; backward recomputes them in reverse chunk order
        self.assertEqual(calls[:3], [8, 8, 4])
        self.assertEqual(sorted(calls[3:]), [4, 8, 8])
        self.assertLessEqual((out_re - out_ref).abs().max().item(), 1e-5)
        for name, grad in grad_ref.items():
            scale = max(grad.abs().max().item(), 1e-6)
            self.assertLessEqual((grad_re[name] - grad).abs().max().item() / scale, 1e-5, name)

    def test_recompute_without_chunk_size(self):
        ref, re = self._pair(recompute=True)
        calls = []
        original = re._routed_weighted_forward

        def counting(*args, **kwargs):
            calls.append(args[0].shape[0])
            return original(*args, **kwargs)

        re._routed_weighted_forward = counting
        torch.manual_seed(4)
        x = torch.randn(2, 5, 32)
        up = torch.randn(2, 5, 32)
        out_ref, _ = self._run(ref, x, up)
        out_re, _ = self._run(re, x, up)
        self.assertEqual(calls, [10, 10])                  # one forward + one recompute, no chunk split
        self.assertLessEqual((out_re - out_ref).abs().max().item(), 1e-5)

    def test_recompute_ignored_in_eval(self):
        ref, re = self._pair(recompute=True)
        ref.eval(), re.eval()
        torch.manual_seed(5)
        x = torch.randn(2, 9, 32)
        with torch.no_grad():
            a = ref(x).output
            b = re(x).output
        self.assertLessEqual((a - b).abs().max().item(), 1e-5)

    def test_grouped_path_supports_chunk_and_recompute(self):
        if not torch.cuda.is_available():
            self.skipTest('grouped is only enabled on CUDA')
        moe = _build(model_dim=32, top_k=2, num_experts=4, num_shared=1, hidden_features=64,
                     use_aux_loss=False, seed=0, dtype=torch.bfloat16).cuda().train()
        moe.chunk_size = 8
        moe.recompute = True
        torch.manual_seed(6)
        x = torch.randn(2, 10, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        out = moe(x).output
        out.float().square().mean().backward()
        self.assertTrue(torch.isfinite(out.float()).all())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad.float()).all())
        self.assertTrue(all(torch.isfinite(p.grad.float()).all()
                            for p in moe.parameters() if p.grad is not None))


class TestAutoParallel(unittest.TestCase):
    '''`MoEFFN` selects `ParallelMoE` automatically from the expert count.'''

    def test_threshold_switches_implementation(self):
        from codon.exp.block.hyper_lastest import MoEFFN
        from codon.block.moe import ParallelMoE

        small = MoEFFN(dim=32, num_experts=8, hidden_features=64)
        big = MoEFFN(dim=32, num_experts=32, hidden_features=64)
        forced = MoEFFN(dim=32, num_experts=32, hidden_features=64, parallel_threshold=None)
        self.assertIsInstance(small.moe, MoE)
        self.assertIsInstance(big.moe, ParallelMoE)
        self.assertIsInstance(forced.moe, MoE)

    def test_parallel_matches_loop_weights(self):
        from codon.exp.block.hyper_lastest import MoEFFN
        from codon.block.moe import ParallelMoE

        torch.manual_seed(0)
        loop = MoEFFN(dim=32, num_experts=8, hidden_features=64)
        par = ParallelMoE.from_moe(loop.moe)
        loop.eval(), par.eval()
        x = torch.randn(1, 9, 32)
        with torch.no_grad():
            a = loop(x)
            b = par(x).output
        self.assertLessEqual((a - b).abs().max().item(), 1e-5)

    def test_qat_disables_parallel(self):
        '''`BasicBlock(qat=...)` must not swap in `ParallelMoE`: the stacked parameter does not support int8 replacement.'''
        from codon.exp.block.hyper_lastest import BasicBlock
        from codon.block.moe import ParallelMoE

        torch.manual_seed(0)
        block = BasicBlock(dim=64, num_heads=4, num_kv_heads=2, num_kda=1,
                           kda_head_k_dim=16, moe_num_experts=32,
                           moe_hidden_features=64, dropout=0.0, qat='ffn')
        self.assertFalse(any(isinstance(cell.inner.ffn.moe, ParallelMoE)
                             for cell in block.layers))
        plain = BasicBlock(dim=64, num_heads=4, num_kv_heads=2, num_kda=1,
                           kda_head_k_dim=16, moe_num_experts=32,
                           moe_hidden_features=64, dropout=0.0)
        self.assertTrue(any(isinstance(cell.inner.ffn.moe, ParallelMoE)
                            for cell in plain.layers))


if __name__ == '__main__':
    unittest.main(verbosity=2)
