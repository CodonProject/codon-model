'''
Regression tests for the cuDNN SDPA dispatch and mixed-precision attention dtype.

1. `codon/ops/attention.py::apply_attention` explicitly selects cuDNN fused
   attention for shapes it supports (CUDA fp16/bf16, head_dim <= 128 and a
   multiple of 8, compute capability >= 8, dropout < 1) and falls back to the
   default backend order when the kernel rejects a call.
2. `codon/block/attention/mha.py::MultiHeadAttention` restores the autocast
   compute dtype on Q/K/V after the QK RMSNorm (which autocast promotes to
   fp32) before attention and before writing the KV cache, so half-precision
   autocast training actually reaches fused half-precision SDPA kernels.
'''
import contextlib
import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codon.block.attention import mha as mha_mod
from codon.model.cache import build_cache
from codon.ops import attention as attention_mod
from codon.ops.attention import _cudnn_sdpa_eligible


_CUDA_SKIP = not torch.cuda.is_available()


def _device_autocast_cases():
    cases = [('cpu', torch.bfloat16)]
    if torch.cuda.is_available():
        cases.append(('cuda', torch.bfloat16))
        if torch.cuda.is_bf16_supported():
            cases.append(('cuda', torch.float16))
    return cases


class TestCudnnSdpaDispatch(unittest.TestCase):
    def test_cpu_tensor_is_not_eligible(self):
        q = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16)
        self.assertFalse(_cudnn_sdpa_eligible(q, 0.0))

    def test_global_switch_disables(self):
        q = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16)
        with mock.patch.object(attention_mod, '_CUDNN_ATTENTION_OK', False):
            self.assertFalse(_cudnn_sdpa_eligible(q, 0.0))

    @unittest.skipIf(_CUDA_SKIP, 'CUDA required')
    def test_shape_and_dtype_rules_on_cuda(self):
        q = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16, device='cuda')
        major, _ = torch.cuda.get_device_capability()
        with mock.patch.object(attention_mod, '_CUDNN_ATTENTION_OK', True):
            self.assertEqual(_cudnn_sdpa_eligible(q, 0.0), major >= 8)
            # fp32 is never routed to the cuDNN half-precision path
            self.assertFalse(_cudnn_sdpa_eligible(q.float(), 0.0))
            # head_dim > 128 and non-multiple-of-8 are unsupported by the kernel
            self.assertFalse(_cudnn_sdpa_eligible(
                torch.randn(1, 2, 8, 256, dtype=torch.bfloat16, device='cuda'), 0.0))
            self.assertFalse(_cudnn_sdpa_eligible(
                torch.randn(1, 2, 8, 12, dtype=torch.bfloat16, device='cuda'), 0.0))
            self.assertFalse(_cudnn_sdpa_eligible(q, 1.0))
            # cuDNN dropout masks have 1/16 resolution; 0.1 is not supported
            self.assertFalse(_cudnn_sdpa_eligible(q, 0.1))
            self.assertFalse(_cudnn_sdpa_eligible(q, 0.3))
            self.assertTrue(_cudnn_sdpa_eligible(q, 0.0625))
            self.assertTrue(_cudnn_sdpa_eligible(q, 0.125))

    @unittest.skipIf(_CUDA_SKIP, 'CUDA required')
    def test_compiled_attention_with_unsupported_dropout_falls_back(self):
        torch.manual_seed(0)
        block = mha_mod.MultiHeadAttention(
            hidden_size=64, num_heads=4, num_kv_heads=2, use_qk_norm=True,
            use_gate=True, bias=False, is_causal=True, dropout=0.1,
        ).cuda().eval()
        x = torch.randn(2, 128, 64, device='cuda')
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            eager_out = block(x).output
            compiled = torch.compile(block, backend='eager')
            compiled_out = compiled(x).output
        self.assertEqual(compiled_out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(compiled_out.float()).all())
        torch.testing.assert_close(compiled_out.float(), eager_out.float(), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(_CUDA_SKIP, 'CUDA required')
    def test_eligible_call_selects_cudnn_backend(self):
        calls = []

        @contextlib.contextmanager
        def recording_kernel(backends):
            calls.append(backends)
            yield

        q = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16, device='cuda')
        with mock.patch.object(attention_mod, 'sdpa_kernel', recording_kernel), \
                mock.patch.object(attention_mod, '_CUDNN_ATTENTION_OK', True):
            out = attention_mod.apply_attention(q, q, q, is_causal=True)
        self.assertTrue(torch.isfinite(out.output).all())
        if torch.cuda.get_device_capability()[0] >= 8:
            from torch.nn.attention import SDPBackend
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], SDPBackend.CUDNN_ATTENTION)
        else:
            self.assertEqual(calls, [])

    @unittest.skipIf(_CUDA_SKIP, 'CUDA required')
    def test_cudnn_rejection_falls_back_to_default_backends(self):
        attempts = []

        @contextlib.contextmanager
        def rejecting_kernel(backends):
            attempts.append(backends)
            raise RuntimeError('cuDNN kernel unavailable for this shape')
            yield  # pragma: no cover

        q = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16, device='cuda')
        with mock.patch.object(attention_mod, 'sdpa_kernel', rejecting_kernel), \
                mock.patch.object(attention_mod, '_CUDNN_ATTENTION_OK', True):
            out = attention_mod.apply_attention(q, q, q, is_causal=True)
        self.assertTrue(torch.isfinite(out.output).all())
        self.assertEqual(len(attempts), 1)

    @unittest.skipIf(_CUDA_SKIP, 'CUDA required')
    def test_bf16_matches_fp32_reference_on_cuda(self):
        torch.manual_seed(0)
        b, hq, hk, seq, d = 1, 4, 2, 32, 64
        q = torch.randn(b, hq, seq, d, device='cuda')
        k = torch.randn(b, hk, seq, d, device='cuda')
        v = torch.randn(b, hk, seq, d, device='cuda')
        k_exp = k.repeat_interleave(hq // hk, dim=1)
        v_exp = v.repeat_interleave(hq // hk, dim=1)
        ref = attention_mod.apply_attention(q, k_exp, v_exp, is_causal=True).output
        out = attention_mod.apply_attention(
            q.bfloat16(), k.bfloat16(), v.bfloat16(), is_causal=True).output
        self.assertEqual(out.dtype, torch.bfloat16)
        err = (out.float() - ref).abs().max().item()
        self.assertLess(err, 5e-2)


class TestAutocastAttentionDtype(unittest.TestCase):
    def _model(self, device):
        torch.manual_seed(0)
        return mha_mod.MultiHeadAttention(
            hidden_size=64, num_heads=4, num_kv_heads=2,
            use_qk_norm=True, use_gate=True, bias=False, is_causal=True,
        ).to(device=device).eval()

    def test_autocast_restores_half_precision_before_attention(self):
        for device, dtype in _device_autocast_cases():
            with self.subTest(device=device, dtype=dtype):
                model = self._model(device)
                x = torch.randn(2, 8, 64, device=device)
                real = attention_mod.apply_attention
                with mock.patch.object(mha_mod, 'apply_attention', wraps=real) as spy:
                    with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype):
                        out = model(x)
                self.assertEqual(len(spy.call_args_list), 1)
                q, k, v = spy.call_args.args[:3]
                self.assertEqual(q.dtype, dtype)
                self.assertEqual(k.dtype, dtype)
                self.assertEqual(v.dtype, dtype)
                self.assertTrue(torch.isfinite(out.output).all())

    def test_autocast_cache_stores_half_precision(self):
        for device, dtype in _device_autocast_cases():
            with self.subTest(device=device, dtype=dtype):
                model = self._model(device)
                x = torch.randn(1, 8, 64, device=device)
                cache = build_cache(model)
                with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype):
                    model(x, past_key_value=cache)
                self.assertEqual(cache.k.dtype, dtype)
                self.assertEqual(cache.v.dtype, dtype)

    def test_autocast_prefill_decode_stays_consistent(self):
        for device, dtype in _device_autocast_cases():
            with self.subTest(device=device, dtype=dtype):
                model = self._model(device)
                x = torch.randn(1, 12, 64, device=device)
                with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype):
                    full = model(x).output
                    cache = build_cache(model)
                    model(x[:, :-1], past_key_value=cache)
                    last = model(x[:, -1:], past_key_value=cache).output
                self.assertEqual(last.dtype, dtype)
                self.assertLess((full[:, -1:].float() - last.float()).abs().max().item(), 5e-2)


if __name__ == '__main__':
    unittest.main()
