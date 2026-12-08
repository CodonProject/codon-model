'''Training acceleration: equivalence and wiring of fused AdamW and `compile_step`.

Run: `python -X utf8 test\test_train_accel.py`
'''
import copy
import sys
import unittest

import torch

sys.path.insert(0, '.')

from codon.motif import MotifA1
from codon.optim import build_adamw
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline


CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if CUDA else 'cpu')


class _StubTokenizer:
    class fast_tokenizer:
        eos_token_id = 0


def _tiny_model():
    return MotifA1(vocab_size=64, model_dim=32, num_layers=2, num_heads=4,
                   num_kv_heads=2, dropout=0.0)


def _pipeline(model, **cfg_kwargs):
    kwargs = dict(compiled=False, use_progress=False, save_every_steps=0,
                  sanity_every_steps=0, grad_clip_norm=1.0)
    kwargs.update(cfg_kwargs)
    cfg = PretrainConfig(**kwargs)
    pipe = PretrainPipeline(model, _StubTokenizer(), cfg, device=str(DEVICE))
    pipe._model = model.to(DEVICE)
    pipe._total_steps = 20
    pipe._build_optimizer_and_scheduler()
    return pipe


class TestBuildAdamW(unittest.TestCase):

    def test_returns_adamw(self):
        model = torch.nn.Linear(8, 8).to(DEVICE)
        opt = build_adamw(model.parameters(), lr=1e-3)
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertEqual(opt.defaults['lr'], 1e-3)

    @unittest.skipUnless(CUDA, 'fused requires CUDA')
    def test_auto_uses_fused_on_cuda(self):
        model = torch.nn.Linear(8, 8).cuda()
        self.assertTrue(build_adamw(model.parameters()).defaults['fused'] is True)
        self.assertIs(build_adamw(model.parameters(), fused=False).defaults['fused'],
                      False)

    def test_cpu_falls_back(self):
        model = torch.nn.Linear(8, 8)                       # CPU
        opt = build_adamw(model.parameters())
        self.assertFalse(opt.defaults['fused'])

    @unittest.skipUnless(CUDA, 'fused requires CUDA')
    def test_fused_matches_plain_updates(self):
        '''With identical initial weights and gradients, fused and default implementations update parameters identically.'''
        torch.manual_seed(0)
        base = torch.nn.Linear(16, 16).cuda()
        grads = torch.randn_like(base.weight), torch.randn_like(base.bias)
        models = [copy.deepcopy(base) for _ in range(2)]
        opts = [build_adamw(models[0].parameters(), lr=1e-2, weight_decay=0.1,
                            fused=False),
                build_adamw(models[1].parameters(), lr=1e-2, weight_decay=0.1,
                            fused=True)]
        for step in range(5):
            for m, o in zip(models, opts):
                o.zero_grad(set_to_none=True)
                m.weight.grad = (grads[0] * (step + 1)).clone()
                m.bias.grad = (grads[1] * (step + 1)).clone()
                o.step()
        for a, b in zip(models[0].parameters(), models[1].parameters()):
            self.assertTrue(torch.allclose(a, b, rtol=1e-5, atol=1e-6))

    @unittest.skipUnless(CUDA, 'fused requires CUDA')
    def test_param_groups(self):
        model = torch.nn.Linear(8, 8).cuda()
        groups = [
            {'params': [model.weight], 'weight_decay': 0.1},
            {'params': [model.bias], 'weight_decay': 0.0},
        ]
        opt = build_adamw(groups, lr=1e-3)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertTrue(opt.defaults['fused'] is True)


class TestCompileStep(unittest.TestCase):

    @unittest.skipUnless(CUDA, 'compile tests require CUDA')
    def test_compile_step_matches_eager(self):
        torch.manual_seed(0)
        model = _tiny_model()
        eager = _pipeline(copy.deepcopy(model), compile_step=False)
        fast = _pipeline(copy.deepcopy(model), compile_step=True)

        self.assertIs(eager._get_step_fn().__func__, PretrainPipeline._fwd_loss_bwd)
        x = torch.randint(0, 64, (2, 33), device=DEVICE)
        y = torch.randint(0, 64, (2, 33), device=DEVICE)

        loss_a = eager.train_step((None, x, y))['loss/train']
        loss_b = fast.train_step((None, x, y))['loss/train']
        # With compile_step on, the step fn is a torch.compile wrapper (no longer a bare bound method)
        self.assertTrue(callable(fast._step_fn))
        self.assertFalse(
            getattr(fast._step_fn, '__func__', None) is PretrainPipeline._fwd_loss_bwd)
        self.assertLess(abs(loss_a - loss_b) / max(abs(loss_a), 1e-6), 5e-2)
        for pa, pb in zip(eager._model.parameters(), fast._model.parameters()):
            self.assertFalse(torch.isnan(pb).any())

    def test_step_fn_is_eager_by_default(self):
        model = _tiny_model()
        pipe = _pipeline(model)
        self.assertIs(pipe._get_step_fn().__func__, PretrainPipeline._fwd_loss_bwd)

    def test_compile_mode_is_threaded(self):
        '''`compile_mode` defaults to 'default' and can be overridden by the config, feeding the compile.'''
        self.assertEqual(PretrainConfig().compile_mode, 'default')
        pipe = _pipeline(_tiny_model(), compile_step=True,
                         compile_mode='reduce-overhead')
        self.assertEqual(pipe._config.compile_mode, 'reduce-overhead')
        self.assertTrue(callable(pipe._get_step_fn()))


if __name__ == '__main__':
    unittest.main()
