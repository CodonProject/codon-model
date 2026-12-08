'''
Phase 1 tests for Value Residual (ResFormer, arXiv:2410.17897).

Covered: the lambda-gate maths, family grouping by value geometry, bit-exact agreement of single layers / family heads with the disabled path,
degradation to identity at lambda1=0, lambda2=1, identity really changing the second layer, and for all three attention kinds
prefill vs token-by-token decode (with cache), gradients, and the end-to-end MotifChord wiring.
'''
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import unittest
from unittest import mock

import torch
import torch.nn as nn

import codon.motif.chord.model as chord_model
from codon.block.attention import GatedDeltaAttention, KimiDeltaAttention, MultiHeadAttention
from codon.block.value_residual import ValueResidualGate
from codon.motif.chord.config import MotifChordConfig
from codon.motif.chord.decoder import HybridDecoder
from codon.model.cache import ModelCache, build_cache
from codon.ops.value_residual import ValueResidualState


B, L, HID = 2, 16, 32
NUM_HEADS = 4
NUM_KV_HEADS = 2
DK = 8


def _cfg(**kw) -> MotifChordConfig:
    base = dict(
        vocab_size=64,
        model_dim=HID,
        num_layers=4,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        dropout=0.0,
        gdn_head_k_dim=DK,
        gdn_expand_v=1.0,
        vision_dim=8,
        audio_dim=8,
    )
    base.update(kw)
    return MotifChordConfig(**base)


def _build_blocks(kind: str, n: int, mode: str) -> list:
    '''Build n attention blocks of one kind directly (GDN / KDA / GQA).'''
    blocks = []
    for _ in range(n):
        if kind == 'gdn':
            blocks.append(GatedDeltaAttention(
                hidden_size=HID, num_heads=NUM_HEADS, head_k_dim=DK,
                expand_v=1.0, value_residual=mode))
        elif kind == 'kda':
            blocks.append(KimiDeltaAttention(
                hidden_size=HID, num_heads=NUM_HEADS, head_k_dim=DK,
                expand_v=1.0, value_residual=mode))
        elif kind == 'gqa':
            blocks.append(MultiHeadAttention(
                hidden_size=HID, num_heads=NUM_HEADS, num_kv_heads=NUM_KV_HEADS,
                use_qk_norm=True, use_gate=True, value_residual=mode))
        else:
            raise ValueError(kind)
    return blocks


def _build_layers(layer_types, mode: str) -> list:
    '''Build n HybridDecoders (used to patch ModelCache / for the end-to-end wiring).'''
    cfg = _cfg(value_residual=mode)
    return [HybridDecoder(cfg, layer_type=t, idx=i) for i, t in enumerate(layer_types)]


def _run_blocks(blocks, x, state, caches=None):
    if caches is None:
        caches = [None] * len(blocks)
    for block, cache in zip(blocks, caches):
        x = block(hidden_states=x, past_key_value=cache,
                  value_residual_state=state).output
    return x


def _run_layers(layers, x, state, caches=None):
    if caches is None:
        caches = [None] * len(layers)
    for layer, cache in zip(layers, caches):
        x = layer(hidden_states=x, past_key_value=cache,
                  value_residual_state=state).output
    return x


def _copy_weights(dst, src):
    '''Copy only the shared parameters (dst-only items such as the lambda gates keep their initial values).'''
    dst.load_state_dict(src.state_dict(), strict=False)


def _set_lambda(block, first: float, current: float):
    gate = block.v_res if hasattr(block, 'v_res') else block.attn.v_res
    for name, value in (('lambda_first', first), ('lambda_current', current)):
        getattr(gate, name).data.fill_(value)


class TestValueResidualGate(unittest.TestCase):
    def test_identity_mix(self):
        state = ValueResidualState()
        gate = ValueResidualGate('identity')
        v1 = torch.randn(B, NUM_HEADS, L, DK)
        v2 = torch.randn(B, NUM_HEADS, L, DK)

        out1 = gate(v1, state)
        self.assertIs(out1, v1, 'the family head must return value unchanged')
        self.assertEqual(len(state), 1)

        out2 = gate(v2, state)
        self.assertTrue(torch.allclose(out2, 0.5 * v1 + 0.5 * v2, atol=1e-6))

    def test_constant_mix(self):
        state = ValueResidualState()
        gate = ValueResidualGate('constant', constant=2.0)
        v1 = torch.randn(B, NUM_HEADS, L, DK)
        v2 = torch.randn(B, NUM_HEADS, L, DK)
        gate(v1, state)
        out = gate(v2, state)
        self.assertTrue(torch.allclose(out, 2.0 * v1 + 2.0 * v2, atol=1e-6))

    def test_learnable_is_parameter_and_gets_grad(self):
        state = ValueResidualState()
        gate = ValueResidualGate('learnable', init=0.5)
        self.assertIsInstance(gate.lambda_first, nn.Parameter)
        self.assertIsInstance(gate.lambda_current, nn.Parameter)

        v1 = torch.randn(B, NUM_HEADS, L, DK, requires_grad=True)
        v2 = torch.randn(B, NUM_HEADS, L, DK, requires_grad=True)
        gate(v1, state)
        out = gate(v2, state)
        out.sum().backward()

        for name in ('lambda_first', 'lambda_current'):
            grad = getattr(gate, name).grad
            self.assertIsNotNone(grad, f'{name} has no gradient')
            self.assertTrue(torch.isfinite(grad).all())

    def test_constant_has_no_grad_params(self):
        gate = ValueResidualGate('constant')
        self.assertEqual(len(list(gate.parameters())), 0)
        state = ValueResidualState()
        gate(torch.randn(B, NUM_HEADS, L, DK), state)
        out = gate(torch.randn(B, NUM_HEADS, L, DK), state)
        self.assertEqual(out.requires_grad, False)

    def test_family_split_by_geometry(self):
        '''GDN [B,4,L,8] and GQA [B,2,L,8] are different families and do not pollute each other.'''
        state = ValueResidualState()
        gate = ValueResidualGate('identity')
        v_gdn = torch.randn(B, NUM_HEADS, L, DK)
        v_gqa = torch.randn(B, NUM_KV_HEADS, L, DK)

        self.assertIs(gate(v_gdn, state), v_gdn)
        self.assertIs(gate(v_gqa, state), v_gqa, 'different value geometries must each register their own V_1')
        self.assertEqual(len(state), 2)

        mixed = gate(torch.randn(B, NUM_HEADS, L, DK), state)
        self.assertEqual(tuple(mixed.shape), (B, NUM_HEADS, L, DK))

    def test_none_state_is_identity(self):
        gate = ValueResidualGate('constant', constant=2.0)
        v = torch.randn(B, NUM_HEADS, L, DK)
        self.assertIs(gate(v, None), v)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            ValueResidualGate('bogus')

    def test_reset(self):
        state = ValueResidualState()
        gate = ValueResidualGate('identity')
        gate(torch.randn(B, NUM_HEADS, L, DK), state)
        self.assertEqual(len(state), 1)
        state.reset()
        self.assertEqual(len(state), 0)


class TestValueResidualAttention(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_default_off_creates_no_module(self):
        for kind in ('gdn', 'kda', 'gqa'):
            with self.subTest(kind=kind):
                block = _build_blocks(kind, 1, 'none')[0].to(self.device)
                self.assertIsNone(block.v_res)

    def test_single_layer_matches_disabled(self):
        '''No V_1 at the family head -> must match value_residual='none' exactly.'''
        for kind in ('gdn', 'kda', 'gqa'):
            with self.subTest(kind=kind):
                torch.manual_seed(0)
                x = torch.randn(B, L, HID, device=self.device)
                base = _build_blocks(kind, 1, 'none')[0].to(self.device).eval()
                vr = _build_blocks(kind, 1, 'learnable')[0].to(self.device).eval()
                _copy_weights(vr, base)

                out_base = base(x).output
                out_vr = vr(x, value_residual_state=ValueResidualState()).output
                self.assertTrue(torch.allclose(out_base, out_vr, atol=1e-6))

    def test_lambda_zero_matches_disabled(self):
        '''With lambda1=0 and lambda2=1, V' = V, so the two-layer stack must match the disabled path.'''
        for kind in ('gdn', 'kda', 'gqa'):
            with self.subTest(kind=kind):
                torch.manual_seed(1)
                x = torch.randn(B, L, HID, device=self.device)
                base = [b.to(self.device).eval() for b in _build_blocks(kind, 2, 'none')]
                vr = [b.to(self.device).eval() for b in _build_blocks(kind, 2, 'learnable')]
                for b, v in zip(base, vr):
                    _copy_weights(v, b)
                    _set_lambda(v, first=0.0, current=1.0)

                out_base = _run_blocks(base, x, None)
                out_vr = _run_blocks(vr, x, ValueResidualState())
                self.assertTrue(torch.allclose(out_base, out_vr, atol=1e-6))

    def test_mix_actually_changes_second_layer(self):
        '''Non-vacuity check: identity mode really changes the second layer's output.'''
        torch.manual_seed(2)
        x = torch.randn(B, L, HID, device=self.device)
        blocks = [b.to(self.device).eval() for b in _build_blocks('gdn', 2, 'identity')]

        out_mix = _run_blocks(blocks, x, ValueResidualState())

        # With the lambda gate set to identity (lambda1=0, lambda2=1) the output must return to the "disabled" behaviour
        for b in blocks:
            _set_lambda(b, first=0.0, current=1.0)
        out_pass = _run_blocks(blocks, x, ValueResidualState())

        self.assertFalse(torch.allclose(out_mix, out_pass, atol=1e-6))

    def test_prefill_vs_token_by_token(self):
        '''With value residual enabled, prefill and token-by-token decode must agree.'''
        for kind, seq in (('gdn', 70), ('kda', 37), ('gqa', 24)):
            with self.subTest(kind=kind):
                torch.manual_seed(3)
                x = torch.randn(B, seq, HID, device=self.device)
                blocks = [b.to(self.device).eval() for b in _build_blocks(kind, 2, 'learnable')]

                full = _run_blocks(blocks, x, ValueResidualState())

                caches = [build_cache(b) for b in blocks]
                steps = []
                for t in range(seq):
                    steps.append(_run_blocks(
                        blocks, x[:, t:t + 1], ValueResidualState(), caches=caches))
                stepwise = torch.cat(steps, dim=1)

                self.assertTrue(torch.allclose(full, stepwise, atol=1e-5))

    def test_gradients_flow_through_mix(self):
        torch.manual_seed(4)
        x = torch.randn(B, L, HID, device=self.device)
        blocks = [b.to(self.device).train() for b in _build_blocks('gdn', 3, 'learnable')]

        out = _run_blocks(blocks, x, ValueResidualState())
        out.pow(2).mean().backward()

        # The family head takes no part in the mix -> its lambda gets no gradient; later layers must receive one
        self.assertIsNone(blocks[0].v_res.lambda_first.grad)
        for b in blocks[1:]:
            for name in ('lambda_first', 'lambda_current'):
                grad = getattr(b.v_res, name).grad
                self.assertIsNotNone(grad, f'{name} has no gradient')
                self.assertTrue(torch.isfinite(grad).all())


class TestValueResidualModel(unittest.TestCase):
    def test_decoder_threads_state(self):
        '''HybridDecoder accepts and consumes value_residual_state for both layer types.'''
        torch.manual_seed(5)
        x = torch.randn(B, L, HID)
        for layer_type, family in (('gdn', (NUM_HEADS, DK)), ('gqa', (NUM_KV_HEADS, DK))):
            with self.subTest(layer_type=layer_type):
                layers = _build_layers([layer_type, layer_type], 'identity')
                for m in layers:
                    m.eval()
                state = ValueResidualState()
                out = _run_layers(layers, x, state)
                self.assertEqual(tuple(out.shape), (B, L, HID))
                self.assertEqual(len(state), 1)
                self.assertIn(family, state.store,
                              f'{layer_type} should register the family key {family}')

    def test_hybrid_stack_registers_both_families(self):
        '''[gqa, gdn, gdn] mixed stack: only 2 families are registered and the GDN V_1 is the first GDN layer.'''
        torch.manual_seed(6)
        x = torch.randn(B, L, HID)
        layers = _build_layers(['gqa', 'gdn', 'gdn'], 'identity')
        for m in layers:
            m.eval()
        state = ValueResidualState()
        out = _run_layers(layers, x, state)

        self.assertEqual(tuple(out.shape), (B, L, HID))
        self.assertEqual(len(state), 2)
        self.assertEqual(set(state.store), {(NUM_HEADS, DK), (NUM_KV_HEADS, DK)})

    def test_motif_chord_forward_and_cache(self):
        '''End to end: MotifChord builds the state, passes it layer by layer, and prefill aligns with decode.'''
        model = _build_model(value_residual='identity')
        model.eval()

        for layer in model.decoder:
            self.assertIsNotNone(layer.attn.v_res, 'every layer should carry a lambda gate')

        torch.manual_seed(7)
        ids = torch.randint(0, 64, (1, 10))

        with torch.no_grad():
            full = model(input_ids=ids).logits

            cache = ModelCache().to(model.device)
            outs = [model(input_ids=ids[:, :5], start_pos=0,
                          past_key_values=cache).logits]
            for t in range(5, 10):
                outs.append(model(input_ids=ids[:, t:t + 1], start_pos=t,
                                  past_key_values=cache).logits)
            stepwise = torch.cat(outs, dim=1)

        self.assertEqual(tuple(full.shape), (1, 10, 64))
        self.assertTrue(torch.allclose(full, stepwise, atol=1e-4))

    def test_motif_chord_default_is_off(self):
        model = _build_model()
        for layer in model.decoder:
            self.assertIsNone(layer.attn.v_res)


class _NoopProjector(nn.Module):
    '''For the MotifChord end-to-end tests: skip the heavyweight vision / audio encoders.'''

    def __init__(self, *args, **kwargs):
        super().__init__()


def _build_model(**kw):
    cfg = _cfg(**kw)
    with mock.patch.object(chord_model, 'MotifChordVisionProjector', _NoopProjector), \
         mock.patch.object(chord_model, 'MotifChordAudioProjector', _NoopProjector), \
         mock.patch.object(chord_model, 'MotifChordVectorProjector', _NoopProjector):
        return chord_model.MotifChord(cfg)


if __name__ == '__main__':
    unittest.main()
