import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import unittest
import torch
import torch.nn.functional as F

from codon.block.attention import KimiDeltaAttention
from codon.block.attention.gdn import GatedRMSNorm
from codon.model.cache import (
    build_cache,
    GatedDeltaAttentionLayerCache,
    KimiDeltaAttentionLayerCache,
)
from codon.ops.attn_cuda.kda import (
    recurrent_kimi_delta_rule,
    chunk_kimi_delta_rule,
    _auto_chunk_size,
    _in_chunk_decay,
    _in_chunk_decay_torch,
)
from codon.ops.attn_cuda.gdn import chunk_gated_delta_rule
from codon.ops.attn_cuda.kda_triton import HAS_TRITON, in_chunk_decay_triton


class TestKimiDeltaRuleOps(unittest.TestCase):
    '''KDA recurrence operator: recurrent (decode) and chunk (prefill) must be numerically equivalent.'''

    def setUp(self):
        torch.manual_seed(0)
        self.B, self.H, self.L, self.Dk, self.Dv = 2, 3, 130, 16, 16

    def _inputs(self, L=None):
        L = self.L if L is None else L
        q = torch.randn(self.B, self.H, L, self.Dk)
        k = torch.randn(self.B, self.H, L, self.Dk)
        q = q / q.norm(dim=-1, keepdim=True)
        k = k / k.norm(dim=-1, keepdim=True)
        v = torch.randn(self.B, self.H, L, self.Dv)
        beta = torch.rand(self.B, self.H, L)
        g = -torch.rand(self.B, self.H, L, self.Dk) * 0.3   # log decay <= 0
        return q, k, v, beta, g

    def test_chunk_matches_recurrent(self):
        '''Must still align when L is not a multiple of chunk_size (covers the tail padding).'''
        q, k, v, beta, g = self._inputs()
        o_ref, S_ref = recurrent_kimi_delta_rule(q, k, v, beta, g)
        for chunk_size in (8, 16, 64):
            with self.subTest(chunk_size=chunk_size):
                o, S = chunk_kimi_delta_rule(q, k, v, beta, g, chunk_size=chunk_size)
                self.assertLess((o - o_ref).abs().max().item(), 1e-5)
                self.assertLess((S - S_ref).abs().max().item(), 1e-5)

    def test_initial_state(self):
        q, k, v, beta, g = self._inputs()
        S0 = torch.randn(self.B, self.H, self.Dk, self.Dv)
        o_ref, S_ref = recurrent_kimi_delta_rule(q, k, v, beta, g, S0)
        o, S = chunk_kimi_delta_rule(q, k, v, beta, g, S0)
        self.assertLess((o - o_ref).abs().max().item(), 1e-5)
        self.assertLess((S - S_ref).abs().max().item(), 1e-5)

    def test_degenerates_to_gdn(self):
        '''With one shared decay per channel KDA must reduce exactly to GDN (scalar forget gate).'''
        q, k, v, beta, g = self._inputs(L=96)
        g_scalar = g[..., 0]
        o_kda, S_kda = chunk_kimi_delta_rule(q, k, v, beta, g[..., :1].expand_as(g))
        o_gdn, S_gdn = chunk_gated_delta_rule(q, k, v, beta, g_scalar)
        self.assertLess((o_kda - o_gdn).abs().max().item(), 1e-5)
        self.assertLess((S_kda - S_gdn).abs().max().item(), 1e-5)

    def test_extreme_per_channel_decay(self):
        '''Half the channels forget instantly (g=-50/step) and half never forget: must not overflow to inf/nan.'''
        q, k, v, beta, _ = self._inputs()
        g = torch.zeros(self.B, self.H, self.L, self.Dk)
        g[..., ::2] = -50.0
        o, S = chunk_kimi_delta_rule(q, k, v, beta, g)
        self.assertTrue(torch.isfinite(o).all())
        self.assertTrue(torch.isfinite(S).all())
        o_ref, S_ref = recurrent_kimi_delta_rule(q, k, v, beta, g)
        self.assertLess((o - o_ref).abs().max().item(), 1e-5)
        self.assertLess((S - S_ref).abs().max().item(), 1e-5)

    def test_large_chunks(self):
        '''The half-decay kernel still matches the recurrence at C=128/256 (multi-level power-of-two factorisation).'''
        q, k, v, beta, g = self._inputs(L=130)
        o_ref, S_ref = recurrent_kimi_delta_rule(q, k, v, beta, g)
        for chunk_size in (128, 256):
            with self.subTest(chunk_size=chunk_size):
                o, S = chunk_kimi_delta_rule(q, k, v, beta, g, chunk_size=chunk_size)
                self.assertLess((o - o_ref).abs().max().item(), 1e-5)
                self.assertLess((S - S_ref).abs().max().item(), 1e-5)

    def test_auto_chunk_size(self):
        '''chunk_size=None picks a tier from L (64 / 128 / 256) and the results still match.'''
        self.assertEqual(_auto_chunk_size(512), 64)
        self.assertEqual(_auto_chunk_size(768), 64)
        self.assertEqual(_auto_chunk_size(769), 128)
        self.assertEqual(_auto_chunk_size(2048), 128)
        self.assertEqual(_auto_chunk_size(3072), 256)
        for L in (130, 800):
            with self.subTest(L=L):
                q, k, v, beta, g = self._inputs(L=L)
                o_ref, S_ref = recurrent_kimi_delta_rule(q, k, v, beta, g)
                o, S = chunk_kimi_delta_rule(q, k, v, beta, g)      # automatic tier
                self.assertLess((o - o_ref).abs().max().item(), 1e-5)
                self.assertLess((S - S_ref).abs().max().item(), 1e-5)

    def test_legacy_tile_size_ignored(self):
        '''The legacy two-level tile scheme's tile_size argument is kept for compatibility and no longer affects results.'''
        q, k, v, beta, g = self._inputs()
        a = chunk_kimi_delta_rule(q, k, v, beta, g, chunk_size=64, tile_size=8)
        b = chunk_kimi_delta_rule(q, k, v, beta, g, chunk_size=64, tile_size=64)
        self.assertLess((a[0] - b[0]).abs().max().item(), 1e-6)


class TestGatedRMSNormActivation(unittest.TestCase):
    '''GatedRMSNorm activation switch: GDN uses silu (the default) and KDA uses sigmoid.'''

    def test_activation_switch(self):
        x = torch.randn(2, 3, 8)
        gate = torch.randn(2, 3, 8)
        silu_norm = GatedRMSNorm(8)
        self.assertEqual(silu_norm.activation, 'silu')
        self.assertTrue(torch.allclose(silu_norm(x, gate), silu_norm(x) * F.silu(gate)))
        sigmoid_norm = GatedRMSNorm(8, activation='sigmoid')
        self.assertTrue(torch.allclose(sigmoid_norm(x, gate), sigmoid_norm(x) * torch.sigmoid(gate)))


class TestKimiDeltaAttention(unittest.TestCase):
    '''KDA block: forward geometry, cache contract, prefill/decode consistency and gradients.'''

    def setUp(self):
        torch.manual_seed(0)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.B, self.L, self.hidden, self.heads = 2, 64, 128, 4
        self.x = torch.randn(self.B, self.L, self.hidden, device=self.device)

    def _model(self, **kwargs):
        return KimiDeltaAttention(
            hidden_size=self.hidden, num_heads=self.heads, head_k_dim=32, **kwargs
        ).to(self.device)

    def test_forward_and_cache(self):
        model = self._model()
        cache = build_cache(model)
        self.assertIsInstance(cache, KimiDeltaAttentionLayerCache)

        # 1. Prefill stage
        res = model(self.x, past_key_value=cache)
        self.assertEqual(res.output.shape, (self.B, self.L, self.hidden))
        self.assertEqual(cache.seq_length, self.L)
        self.assertEqual(cache.state.shape, (self.B, self.heads, 32, 32))

        # 2. Single-step decode stage
        x_next = torch.randn(self.B, 1, self.hidden, device=self.device)
        res = model(x_next, past_key_value=cache)
        self.assertEqual(res.output.shape, (self.B, 1, self.hidden))
        self.assertEqual(cache.seq_length, self.L + 1)

    def test_cache_type_inherits_gdn(self):
        '''Inherits the GDN cache so exp_loop._payload_to_cache's isinstance dispatch can reuse it.'''
        cache = build_cache(self._model())
        self.assertIsInstance(cache, GatedDeltaAttentionLayerCache)

    def test_payload_contract(self):
        model = self._model()
        out = model(self.x)                      # no cache -> returns a payload
        self.assertIsNone(out.past_key_value)
        self.assertIn('state', out.payload)
        self.assertIn('conv_state', out.payload)
        self.assertEqual(out.payload['state'].shape, (self.B, self.heads, 32, 32))
        self.assertEqual(len(out.payload['conv_state']), 3)

        cache = KimiDeltaAttentionLayerCache.from_payload(out.payload)
        self.assertEqual(cache.seq_length, 0)
        res = model(self.x[:, -1:], past_key_value=cache)
        self.assertEqual(res.output.shape, (self.B, 1, self.hidden))

    def test_prefill_matches_token_by_token(self):
        '''Full-sequence forward (chunk path) and token-by-token decode (recurrent path) must agree.'''
        model = self._model().eval()
        with torch.no_grad():
            full = model(self.x).output
            cache = build_cache(model)
            steps = [model(self.x[:, t:t + 1], past_key_value=cache).output for t in range(self.L)]
            stepwise = torch.cat(steps, dim=1)
        self.assertLess((full - stepwise).abs().max().item(), 1e-4)

    def test_backward_pass(self):
        model = self._model()
        x = self.x.clone().requires_grad_(True)
        model(x).output.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())
        for name, param in model.named_parameters():
            if param.grad is None:
                self.fail(f'{name} received no gradient')

    def test_expand_v_and_odd_length(self):
        '''expand_v != 1 (dv > dk) with L not a multiple of chunk_size.'''
        model = self._model(expand_v=2.0)
        x = torch.randn(self.B, 37, self.hidden, device=self.device)
        self.assertEqual(model(x).output.shape, (self.B, 37, self.hidden))
        with torch.no_grad():
            full = model(x).output
            cache = build_cache(model)
            steps = [model(x[:, t:t + 1], past_key_value=cache).output for t in range(37)]
            stepwise = torch.cat(steps, dim=1)
        self.assertLess((full - stepwise).abs().max().item(), 1e-4)

    def test_allow_neg_eigval(self):
        model = self._model(allow_neg_eigval=True)
        res = model(self.x)
        self.assertEqual(res.output.shape, (self.B, self.L, self.hidden))
        self.assertTrue(torch.isfinite(res.output).all())

    def test_rejects_wrong_cache(self):
        model = self._model()
        with self.assertRaises(TypeError):
            model(self.x, past_key_value=GatedDeltaAttentionLayerCache())

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
    def test_compiled_forward_matches_eager(self):
        '''compile_forward=True (eval, no cache) matches eager numerically.'''
        eager = self._model().to(torch.bfloat16).eval()
        compiled = self._model(compile_forward=True).to(torch.bfloat16).eval()
        compiled.load_state_dict(eager.state_dict())

        def cos(a, b):
            return torch.nn.functional.cosine_similarity(
                a.flatten().float(), b.flatten().float(), dim=0).item()

        with torch.no_grad():
            for x in (self.x.to(torch.bfloat16),
                      torch.randn_like(self.x).to(torch.bfloat16)):
                ref = eager(x).output
                got = compiled(x).output
                self.assertIsNotNone(compiled._compiled_forward)
                self.assertLess((got.float() - ref.float()).abs().max().item()
                                / ref.float().abs().max().item(), 2e-2)
                self.assertGreater(cos(got, ref), 0.999)

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
    def test_compiled_forward_skipped_in_training_and_decode(self):
        '''compile only applies in eval + no cache; training/decode stay eager.'''
        model = self._model(compile_forward=True).to(self.device)
        model.train()
        model(self.x)
        self.assertIsNone(model._compiled_forward)

        model.eval()
        cache = build_cache(model)
        model(self.x, past_key_value=cache)                  # with cache -> eager
        self.assertIsNone(model._compiled_forward)

    @unittest.skipUnless(torch.cuda.is_available(), 'autocast tests require CUDA')
    def test_train_step_under_autocast(self):
        '''bf16 weights + outer bf16 autocast + backward (the training scripts' default form) must not raise a dtype error.

        The operator upcasts to fp32 explicitly; if the outer autocast lowers `@` to bf16 and returns bf16,
        writing back into the fp32 block kernel triggers `Index put requires the source and destination
        dtypes match`. The operator therefore runs in its own autocast-disabled context.
        '''
        from codon.ops.attn_cuda.kda import chunk_kimi_delta_rule

        model = self._model().to(self.device).to(torch.bfloat16)
        model.train()
        x = self.x.to(torch.bfloat16)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            out = model(x)
            loss = out.output.float().pow(2).mean()
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                            for p in model.parameters()))

        B, H, L, Dk, Dv = 1, 2, 16, 8, 8
        q = torch.randn(B, H, L, Dk, device=self.device, dtype=torch.bfloat16)
        k = torch.randn(B, H, L, Dk, device=self.device, dtype=torch.bfloat16)
        v = torch.randn(B, H, L, Dv, device=self.device, dtype=torch.bfloat16)
        beta = torch.rand(B, H, L, device=self.device, dtype=torch.bfloat16)
        g = -torch.rand(B, H, L, Dk, device=self.device, dtype=torch.bfloat16)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            o, S = chunk_kimi_delta_rule(q, k, v, beta, g)
        self.assertEqual(o.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(o).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
    def test_compiled_op_matches_eager(self):
        '''compile_op=True's block kernel matches the eager forward/gradients (fp32).'''
        from codon.ops.attn_cuda.kda import chunk_kimi_delta_rule

        torch.manual_seed(0)
        B, H, L, Dk, Dv = 1, 2, 40, 8, 8
        base = [
            torch.randn(B, H, L, Dk, device=self.device),
            torch.randn(B, H, L, Dk, device=self.device),
            torch.randn(B, H, L, Dv, device=self.device),
            torch.rand(B, H, L, device=self.device),
            -torch.rand(B, H, L, Dk, device=self.device),
        ]

        def run(op):
            tensors = [t.clone().requires_grad_(True) for t in base]
            o, S = op(*tensors)
            (o.float().pow(2).mean() + S.float().pow(2).mean() * 0.01).backward()
            return o.detach(), S.detach(), [t.grad for t in tensors]

        o_e, S_e, g_e = run(chunk_kimi_delta_rule)
        o_c, S_c, g_c = run(torch.compile(chunk_kimi_delta_rule, dynamic=False))
        self.assertLess((o_c - o_e).abs().max().item(), 1e-4)
        self.assertLess((S_c - S_e).abs().max().item(), 1e-4)
        for a, b in zip(g_e, g_c):
            self.assertLess((b - a).abs().max().item(), 1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
    def test_compile_op_train_step(self):
        '''compile_op=True works in train mode: bf16 + autocast + backward match eager.'''
        eager = self._model().to(torch.bfloat16)
        comp = self._model(compile_op=True).to(torch.bfloat16)
        comp.load_state_dict(eager.state_dict())
        eager.train(), comp.train()
        x = self.x.to(torch.bfloat16)

        outs = []
        for model in (eager, comp):
            for p in model.parameters():
                p.grad = None
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                out = model(x).output
            out.float().pow(2).mean().backward()
            outs.append(out.detach())

        self.assertIsNone(eager._compiled_chunk)
        self.assertIsNotNone(comp._compiled_chunk)
        ref, got = outs[0].float(), outs[1].float()
        self.assertLess((got - ref).abs().max().item() / ref.abs().max().item(), 2e-2)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item(),
            0.999,
        )
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                            for p in comp.parameters()))

        # A second call with the same shape reuses the same compiled artifact
        cached = comp._compiled_chunk
        comp(x)
        self.assertIs(comp._compiled_chunk, cached)

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
    def test_compile_train_matches_eager(self):
        '''compile_train=True compiles the whole layer in train mode; outputs and gradients match eager.'''
        eager = self._model().to(torch.bfloat16)
        comp = self._model(compile_train=True).to(torch.bfloat16)
        comp.load_state_dict(eager.state_dict())
        eager.train(), comp.train()
        x = self.x.to(torch.bfloat16)

        outs = []
        for model in (eager, comp):
            for p in model.parameters():
                p.grad = None
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                out = model(x).output
            out.float().pow(2).mean().backward()
            outs.append(out.detach())

        self.assertIsNone(eager._compiled_forward)
        self.assertIsNotNone(comp._compiled_forward)
        self.assertEqual(comp._compiled_key, 'train')
        ref, got = outs[0].float(), outs[1].float()
        self.assertLess((got - ref).abs().max().item() / ref.abs().max().item(), 2e-2)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item(),
            0.999,
        )
        for name, p in comp.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), name)

    @unittest.skipUnless(torch.cuda.is_available(), 'compile tests require CUDA')
    def test_compile_train_skips_decode_and_op_compile(self):
        '''Decode with a cache does not use whole-layer compile, and whole-layer compile does not stack operator compile.'''
        from codon.ops.attn_cuda.kda import chunk_kimi_delta_rule

        model = self._model(compile_train=True, compile_op=True).to(torch.bfloat16)
        model.train()
        model(self.x.to(torch.bfloat16))
        self.assertEqual(model._compiled_key, 'train')
        # The operator compile gets inlined: _chunk_rule() returns the eager version in train mode
        self.assertIs(model._chunk_rule(), chunk_kimi_delta_rule)
        self.assertIsNone(model._compiled_chunk)

        model.eval()
        cache = build_cache(model)
        with torch.no_grad():
            model(self.x.to(torch.bfloat16), past_key_value=cache)   # with cache -> eager
        self.assertEqual(model._compiled_key, 'train')          # not overwritten by the eval compile


@unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON, 'Triton decay tests require CUDA + Triton')
class TestKimiDeltaDecayTriton(unittest.TestCase):
    '''Triton in-chunk decay kernel: forward/gradients match the torch reference, including edges.'''

    def setUp(self):
        torch.manual_seed(0)

    def _decay_grads(self, fn, q, k, g, d_attn, d_coll):
        q, k, g = (t.detach().clone().requires_grad_(True) for t in (q, k, g))
        attn, coll = fn(q, k, g)
        ((attn * d_attn).sum() + (coll * d_coll).sum()).backward()
        return (attn.detach(), coll.detach()), [q.grad, k.grad, g.grad]

    def test_in_chunk_decay_matches_torch(self):
        '''Kernel vs torch reference for tail chunk lengths, non-power-of-two Dk, C<BLOCK and C=256.'''
        shapes = [
            (1, 2, 2, 16, 16),     # C == BLOCK
            (1, 2, 2, 8, 48),      # C < BLOCK, Dk non-power-of-two
            (1, 2, 2, 16, 48),
            (1, 2, 2, 128, 128),   # C=128 multi-tile diagonal + off-diagonal
            (1, 1, 1, 256, 256),   # max supported Dk
            (1, 1, 3, 32, 16),     # N > 1
        ]
        for B, H, N, C, Dk in shapes:
            with self.subTest(C=C, Dk=Dk):
                q = torch.randn(B, H, N, C, Dk, device='cuda')
                k = torch.randn(B, H, N, C, Dk, device='cuda')
                g = (-torch.rand(B, H, N, C, Dk, device='cuda') * 0.5).cumsum(-2)
                # arbitrary (including upper-triangular) incoming gradients exercise every atomic path
                d_attn = torch.randn(B, H, N, C, C, device='cuda')
                d_coll = torch.randn(B, H, N, C, C, device='cuda')
                (a_t, c_t), grads_t = self._decay_grads(
                    _in_chunk_decay_torch, q, k, g, d_attn, d_coll)
                (a_r, c_r), grads_r = self._decay_grads(
                    in_chunk_decay_triton, q, k, g, d_attn, d_coll)
                self.assertLess((a_t - a_r).abs().max().item(), 1e-4)
                self.assertLess((c_t - c_r).abs().max().item(), 1e-4)
                for name, x, y in zip(('dq', 'dk', 'dg'), grads_t, grads_r):
                    self.assertTrue(torch.isfinite(y).all(), name)
                    self.assertLess((x - y).abs().max().item(), 1e-4, name)

    def test_extreme_decay_matches_torch(self):
        '''Instant-forget channels (g=-50/step) must stay finite and match the torch reference.'''
        B, H, N, C, Dk = 1, 2, 2, 32, 48
        q = torch.randn(B, H, N, C, Dk, device='cuda')
        k = torch.randn(B, H, N, C, Dk, device='cuda')
        g = torch.zeros(B, H, N, C, Dk, device='cuda')
        g[..., ::2] = -50.0
        g = g.cumsum(-2)
        d_attn = torch.randn(B, H, N, C, C, device='cuda')
        d_coll = torch.randn(B, H, N, C, C, device='cuda')
        (a_t, c_t), grads_t = self._decay_grads(
            _in_chunk_decay_torch, q, k, g, d_attn, d_coll)
        (a_r, c_r), grads_r = self._decay_grads(
            in_chunk_decay_triton, q, k, g, d_attn, d_coll)
        for y in (a_r, c_r, *grads_r):
            self.assertTrue(torch.isfinite(y).all())
        self.assertLess((a_t - a_r).abs().max().item(), 1e-4)
        self.assertLess((c_t - c_r).abs().max().item(), 1e-4)
        for x, y in zip(grads_t, grads_r):
            self.assertLess((x - y).abs().max().item(), 1e-4)

    def test_chunk_op_backends_match(self):
        '''Whole chunk operator: outputs, final state and all input gradients match across backends.'''
        configs = [
            (2, 3, 130, 16, 16, 8, 0.3),      # tail padding with C=8
            (2, 3, 130, 16, 16, 64, 0.3),     # tail padding with C=64
            (2, 2, 37, 48, 48, 16, 0.3),      # Dk non-power-of-two, odd length
            (1, 2, 65, 128, 128, 128, 0.3),
            (1, 2, 200, 128, 128, 128, 0.3),  # partial tail chunk
        ]
        for B, H, L, Dk, Dv, cs, gscale in configs:
            with self.subTest(L=L, Dk=Dk, chunk_size=cs):
                q = torch.randn(B, H, L, Dk, device='cuda')
                k = torch.randn(B, H, L, Dk, device='cuda')
                q = q / q.norm(dim=-1, keepdim=True)
                k = k / k.norm(dim=-1, keepdim=True)
                v = torch.randn(B, H, L, Dv, device='cuda')
                beta = torch.rand(B, H, L, device='cuda')
                g = -torch.rand(B, H, L, Dk, device='cuda') * gscale

                def run(backend):
                    tensors = [t.detach().clone().requires_grad_(True) for t in (q, k, v, beta, g)]
                    o, S = chunk_kimi_delta_rule(*tensors, chunk_size=cs, backend=backend)
                    (o.float().pow(2).mean() + S.float().pow(2).mean() * 0.01).backward()
                    return o.detach(), S.detach(), [t.grad for t in tensors]

                o_t, S_t, grads_t = run('torch')
                o_r, S_r, grads_r = run('triton')
                self.assertLess((o_t - o_r).abs().max().item(), 1e-5)
                self.assertLess((S_t - S_r).abs().max().item(), 1e-5)
                for name, x, y in zip(('q', 'k', 'v', 'beta', 'g'), grads_t, grads_r):
                    self.assertTrue(torch.isfinite(y).all(), name)
                    self.assertLess((x - y).abs().max().item(), 1e-5, name)

    def test_backend_contract_and_fallback(self):
        '''Invalid names raise; CPU / Dk>256 falls back to torch under "auto" and raises under "triton".'''
        q = torch.randn(1, 1, 32, 32, device='cuda')
        k = torch.randn(1, 1, 32, 32, device='cuda')
        v = torch.randn(1, 1, 32, 32, device='cuda')
        beta = torch.rand(1, 1, 32, device='cuda')
        g = -torch.rand(1, 1, 32, 32, device='cuda') * 0.1

        with self.assertRaises(ValueError):
            chunk_kimi_delta_rule(q, k, v, beta, g, chunk_size=16, backend='bogus')
        with self.assertRaises(RuntimeError):
            chunk_kimi_delta_rule(
                q.cpu(), k.cpu(), v.cpu(), beta.cpu(), g.cpu(), chunk_size=16, backend='triton')

        # Dk > 256: the Triton decay kernel is not applicable; "auto" must equal the torch path.
        Dk = 320
        q2 = torch.randn(1, 1, 2, 32, Dk, device='cuda')
        k2 = torch.randn(1, 1, 2, 32, Dk, device='cuda')
        g2 = (-torch.rand(1, 1, 2, 32, Dk, device='cuda') * 0.5).cumsum(-2)
        a_auto, c_auto = _in_chunk_decay(q2, k2, g2, 'auto')
        a_t, c_t = _in_chunk_decay(q2, k2, g2, 'torch')
        self.assertLess((a_auto - a_t).abs().max().item(), 1e-6)
        self.assertLess((c_auto - c_t).abs().max().item(), 1e-6)
        with self.assertRaises(RuntimeError):
            _in_chunk_decay(q2, k2, g2, 'triton')



if __name__ == '__main__':
    unittest.main()
