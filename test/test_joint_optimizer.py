'''Tests for the joint (Muon + AdamW) optimizer.

Covers classification in ``build_muon_adamw``, update parity with separate
Muon/AdamW optimizers, LR scheduling across the joint parameter groups,
checkpoint round-trips / validation, ZeRO child wrapping, and the
``PretrainPipeline(joint_optimizer=True)`` integration including loading a
legacy separate-optimizer checkpoint.

Run with: python -m pytest test/test_joint_optimizer.py -q
'''
import os
import socket
import sys
import unittest

import pytest

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp

from codon.motif.motif_a1 import MotifA1
from codon.optim import (
    JointOptimizer,
    Muon,
    ZeroRedundancyOptimizer,
    build_adamw,
    build_muon_adamw,
)
from codon.pipeline.pretrain import (
    PretrainConfig,
    PretrainPipeline,
    WarmupCosineSchedule,
)


def _muon_kernel_ref(p_data, grad, buf, lr, scale, momentum, nesterov, ns_steps,
                     weight_decay=0.0):
    '''Pure-Python copy of ``muon_kernel_step`` (CPU tests need no inductor).'''
    original_shape = grad.shape
    if len(original_shape) > 2:
        grad = grad.view(original_shape[0], -1)
    if weight_decay != 0.0:
        p_data.mul_(1.0 - lr * weight_decay)
    buf.mul_(momentum).add_(grad)
    g = grad.add(buf, alpha=momentum) if nesterov else buf
    M, N = g.shape
    transpose = M > N
    if transpose:
        g = g.T
    X = g.to(torch.float32)
    X = X / (X.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(ns_steps):
        XXT = X @ X.T
        XXT2 = XXT @ XXT
        X = torch.addmm(X, b * XXT + c * XXT2, X, beta=a, alpha=1.0)
    if transpose:
        X = X.T
    g_orth = X.to(grad.dtype)
    if len(original_shape) > 2:
        g_orth = g_orth.view(original_shape)
    p_data.add_(g_orth * (lr * scale), alpha=-1.0)


@pytest.fixture(autouse=True)
def _no_inductor(monkeypatch):
    import codon.optim.muon as muon_mod
    monkeypatch.setattr(muon_mod, 'muon_kernel_step', _muon_kernel_ref)


def _assert_state_equal(a, b, path='root'):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), path
        assert torch.equal(a, b), f'tensor mismatch at {path}'
        return
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f'dict keys mismatch at {path}'
        for k in a:
            if k == 'step':
                assert int(a[k]) == int(torch.as_tensor(b[k])), f'step mismatch at {path}'
            else:
                _assert_state_equal(a[k], b[k], f'{path}.{k}')
        return
    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f'seq mismatch at {path}'
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_state_equal(x, y, f'{path}[{i}]')
        return
    assert a == b, f'value mismatch at {path}: {a!r} != {b!r}'


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(11, 6)
        self.fc1 = nn.Linear(6, 8)
        self.fc2 = nn.Linear(8, 4)
        self.norm = nn.LayerNorm(4)
        self.proj_out = nn.Linear(4, 11, bias=False)

    def forward(self, x):
        return self.proj_out(self.norm(self.fc2(torch.relu(self.fc1(self.emb(x))))))


class TestJointOptimizer(unittest.TestCase):

    def test_build_muon_adamw_classification(self):
        model = _TinyModel()
        joint = build_muon_adamw(
            model.named_parameters(), lr=0.01, weight_decay=0.1,
            muon_lr_multiplier=2.0,
        )
        self.assertIsInstance(joint, JointOptimizer)
        self.assertEqual(list(joint.child_optimizers), ['adamw', 'muon'])
        muon_ids = {
            id(p) for g in joint.child_optimizers['muon'].param_groups
            for p in g['params']
        }
        # 2-D weights go to Muon; embedding / proj_out / norm / biases do not.
        self.assertEqual(muon_ids, {id(model.fc1.weight), id(model.fc2.weight)})
        adamw = joint.child_optimizers['adamw']
        self.assertEqual(
            [g['lr'] for g in joint.param_groups],
            [0.01, 0.01, 0.02],
        )
        # 2 AdamW groups (decay + no_decay) and one Muon group.
        self.assertEqual(joint.param_groups, adamw.param_groups + joint.child_optimizers['muon'].param_groups)

    def test_step_matches_separate_optimizers(self):
        torch.manual_seed(0)
        a = nn.Parameter(torch.randn(6, 6))
        b = nn.Parameter(torch.randn(6))
        a_ref = nn.Parameter(a.detach().clone())
        b_ref = nn.Parameter(b.detach().clone())
        joint = build_muon_adamw([('w', a), ('n', b)], lr=0.05, muon_lr_multiplier=1.5)
        adamw = build_adamw(
            [{'params': [b_ref], 'weight_decay': 0.0}],
            lr=0.05, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
        )
        muon = Muon([a_ref], lr=0.075, momentum=0.95, ns_steps=5)
        for _ in range(3):
            for p, q in ((a, a_ref), (b, b_ref)):
                g = torch.randn_like(p)
                p.grad = g.clone()
                q.grad = g.clone()
            joint.step()
            adamw.step()
            muon.step()
        torch.testing.assert_close(a, a_ref)
        torch.testing.assert_close(b, b_ref)

    def test_zero_grad_and_closure(self):
        p1 = nn.Parameter(torch.randn(4, 4))
        p2 = nn.Parameter(torch.randn(4))
        joint = build_muon_adamw([('w', p1), ('n', p2)], lr=0.01)
        p1.grad = torch.ones_like(p1)
        p2.grad = torch.ones_like(p2)
        joint.zero_grad(set_to_none=True)
        self.assertIsNone(p1.grad)
        self.assertIsNone(p2.grad)

        calls = []

        def closure():
            calls.append(1)
            return torch.tensor(0.5)

        p1.grad = torch.ones_like(p1)
        p2.grad = torch.ones_like(p2)
        loss = joint.step(closure=closure)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(loss.item(), 0.5)

    def test_scheduler_updates_all_groups_and_keeps_ratio(self):
        p1 = nn.Parameter(torch.randn(5, 5))
        p_decay = nn.Parameter(torch.randn(4, 4))
        p2 = nn.Parameter(torch.randn(5))
        joint = build_muon_adamw(
            [('w', p1), ('proj_out.weight', p_decay), ('n', p2)],
            lr=0.1, muon_lr_multiplier=2.0,
        )
        # param_groups: AdamW decay, AdamW no_decay, Muon.
        self.assertEqual(len(joint.param_groups), 3)
        sched = WarmupCosineSchedule(joint, warmup_steps=2, total_steps=10, min_lr_ratio=0.1)
        for p in (p1, p_decay, p2):
            p.grad = torch.ones_like(p)
        for _ in range(4):
            joint.step()
            sched.step()
            lrs = [g['lr'] for g in joint.param_groups]
            self.assertAlmostEqual(lrs[0], lrs[1], places=8)
            self.assertAlmostEqual(lrs[2], 2.0 * lrs[0], places=8)
            # Scheduler assignment is visible inside each child optimizer.
            self.assertEqual(
                joint.child_optimizers['adamw'].param_groups[0]['lr'], lrs[0])
            self.assertEqual(
                joint.child_optimizers['muon'].param_groups[0]['lr'], lrs[2])

    def test_scheduler_resume_keeps_new_schedule_horizon(self):
        '''Resuming with a new plan (e.g. overfit) must use the new total_steps.'''
        p = nn.Parameter(torch.randn(3))
        opt = torch.optim.SGD([p], lr=1.0)
        old = WarmupCosineSchedule(opt, warmup_steps=2, total_steps=10, min_lr_ratio=0.1)
        for _ in range(3):
            old.step()
        state = old.state_dict()

        new_opt = torch.optim.SGD([p], lr=1.0)
        new = WarmupCosineSchedule(new_opt, warmup_steps=2, total_steps=20, min_lr_ratio=0.1)
        new.load_state_dict(state)
        self.assertEqual(new.total_steps, 20)
        self.assertEqual(new.warmup_steps, 2)
        self.assertEqual(new.last_epoch, 3)

        new.step()  # last_epoch -> 4
        ref = WarmupCosineSchedule(
            torch.optim.SGD([p], lr=1.0), warmup_steps=2, total_steps=20, min_lr_ratio=0.1)
        for _ in range(4):
            ref.step()
        self.assertAlmostEqual(new.get_last_lr()[0], ref.get_last_lr()[0], places=8)

    def test_state_dict_roundtrip_and_validation(self):
        torch.manual_seed(2)
        p1 = nn.Parameter(torch.randn(5, 5))
        p2 = nn.Parameter(torch.randn(5))
        joint = build_muon_adamw([('w', p1), ('n', p2)], lr=0.05, muon_lr_multiplier=1.5)
        for _ in range(2):
            p1.grad = torch.randn_like(p1)
            p2.grad = torch.randn_like(p2)
            joint.step()
        sd = joint.state_dict()
        self.assertIn('__joint_optimizer__', sd)
        self.assertEqual(sd['kinds']['muon'], 'Muon')

        q1 = nn.Parameter(p1.detach().clone())
        q2 = nn.Parameter(p2.detach().clone())
        joint2 = build_muon_adamw([('w', q1), ('n', q2)], lr=0.05, muon_lr_multiplier=1.5)
        joint2.load_state_dict(sd)
        _assert_state_equal(joint2.state_dict(), sd)

        # Missing marker / mismatched child names are rejected.
        with self.assertRaises(ValueError):
            joint2.load_state_dict({'state': {}, 'param_groups': []})
        bad = dict(sd)
        bad['optimizers'] = dict(sd['optimizers'])
        bad['optimizers']['sgd'] = bad['optimizers'].pop('muon')
        with self.assertRaises(ValueError):
            joint2.load_state_dict(bad)

        # Continuing both optimizers with identical gradients stays in lockstep.
        for _ in range(2):
            g1, g2 = torch.randn_like(p1), torch.randn_like(p2)
            p1.grad = g1
            p2.grad = g2
            joint.step()
            q1.grad, q2.grad = g1.clone(), g2.clone()
            joint2.step()
        torch.testing.assert_close(q1, p1)
        torch.testing.assert_close(q2, p2)

    def test_load_legacy_state_dict(self):
        torch.manual_seed(3)
        p1 = nn.Parameter(torch.randn(4, 4))
        p2 = nn.Parameter(torch.randn(4))
        adamw = build_adamw(
            [{'params': [p2], 'weight_decay': 0.0}], lr=0.05)
        muon = Muon([p1], lr=0.05)
        for _ in range(2):
            p1.grad = torch.randn_like(p1)
            p2.grad = torch.randn_like(p2)
            adamw.step()
            muon.step()
        legacy_adamw, legacy_muon = adamw.state_dict(), muon.state_dict()

        q1 = nn.Parameter(p1.detach().clone())
        q2 = nn.Parameter(p2.detach().clone())
        joint = build_muon_adamw([('w', q1), ('n', q2)], lr=0.05)
        joint.load_legacy_state_dict(legacy_adamw, legacy_muon)
        _assert_state_equal(joint.child_optimizers['adamw'].state_dict(), legacy_adamw)
        _assert_state_equal(joint.child_optimizers['muon'].state_dict(), legacy_muon)

    def test_validation_and_replace_children(self):
        p1 = nn.Parameter(torch.randn(4, 4))
        p2 = nn.Parameter(torch.randn(4))
        with self.assertRaises(TypeError):
            JointOptimizer({'a': object()})
        a = build_adamw([{'params': [p2], 'weight_decay': 0.0}])
        with self.assertRaises(ValueError):
            JointOptimizer({'x': build_adamw([{'params': [p2]}]),
                            'y': a})
        joint = build_muon_adamw([('w', p1), ('n', p2)], lr=0.01)
        with self.assertRaises(RuntimeError):
            joint.add_param_group({'params': []})

        wrapped = {
            name: ZeroRedundancyOptimizer(
                child,
                shard_mode='param' if name == 'muon' else 'element',
                average=True,
            )
            for name, child in joint.child_optimizers.items()
        }
        joint.replace_children(wrapped)
        self.assertTrue(all(
            isinstance(c, ZeroRedundancyOptimizer)
            for c in joint.child_optimizers.values()
        ))
        p1.grad = torch.randn_like(p1)
        p2.grad = torch.randn_like(p2)
        joint.step()
        self.assertEqual(len(joint.state), 2)

        with self.assertRaises(ValueError):
            joint.replace_children({'adamw': wrapped['adamw']})

    def test_state_is_live_child_view(self):
        p1 = nn.Parameter(torch.randn(4, 4))
        p2 = nn.Parameter(torch.randn(4))
        joint = build_muon_adamw([('w', p1), ('n', p2)], lr=0.05)
        self.assertEqual(len(joint.state), 0)
        p1.grad = torch.randn_like(p1)
        p2.grad = torch.randn_like(p2)
        joint.step()
        view = joint.state
        self.assertEqual(len(view), 2)
        self.assertIn(p1, view)
        self.assertIn(p2, view)
        # Looking up a Muon parameter must not insert an empty entry into the
        # AdamW child's defaultdict state.
        self.assertNotIn(p1, joint.child_optimizers['adamw'].state)
        # The view is live: steps taken after it was created stay visible.
        joint.step()
        self.assertIs(
            view[p1],
            joint.child_optimizers['muon'].state[p1],
        )
        self.assertIs(
            view[p2],
            joint.child_optimizers['adamw'].state[p2],
        )

    def test_replace_children_keeps_order(self):
        p1 = nn.Parameter(torch.randn(4, 4))
        p2 = nn.Parameter(torch.randn(4))
        joint = build_muon_adamw([('w', p1), ('n', p2)], lr=0.05)
        order = list(joint.child_optimizers)
        self.assertEqual([g['lr'] for g in joint.param_groups],
                         [g['lr'] for opt in joint.child_optimizers.values()
                          for g in opt.param_groups])
        wrapped = {
            name: ZeroRedundancyOptimizer(
                opt, shard_mode='param' if name == 'muon' else 'element')
            for name, opt in reversed(list(joint.child_optimizers.items()))
        }
        joint.replace_children(wrapped)
        self.assertEqual(list(joint.child_optimizers), order)


class _FakeTokenizer:
    class _Fast:
        eos_token_id = 0

    fast_tokenizer = _Fast()


def _tiny_motif():
    return MotifA1(
        vocab_size=64, model_dim=32, num_layers=2, num_heads=4,
        num_kv_heads=2, dropout=0.0,
    )


def _pretrain_pipeline(model, **overrides):
    config = PretrainConfig(
        compiled=False, save_every_steps=0, use_progress=False,
        sanity_every_steps=0, **overrides,
    )
    pipeline = PretrainPipeline(model, _FakeTokenizer(), config)
    pipeline._total_steps = 4
    pipeline._build_optimizer_and_scheduler()
    return pipeline


class TestPretrainJointOptimizer(unittest.TestCase):

    def test_joint_optimizer_config(self):
        model = _tiny_motif()
        pipeline = _pretrain_pipeline(
            model, use_muon=True, joint_optimizer=True, muon_lr_multiplier=2.0)
        opts = pipeline.optimizers()
        self.assertEqual(set(opts), {'backbone'})
        joint = opts['backbone']
        self.assertIsInstance(joint, JointOptimizer)
        self.assertEqual(set(joint.child_optimizers), {'adamw', 'muon'})
        self.assertAlmostEqual(
            joint.child_optimizers['muon'].param_groups[0]['lr'],
            2.0 * pipeline._config.learning_rate, places=7)
        self.assertEqual(set(pipeline._schedulers), {'backbone'})
        self.assertIsInstance(pipeline._scheduler, WarmupCosineSchedule)

        # One training step updates both children through the joint optimizer.
        ids = torch.randint(0, 64, (2, 8))
        batch = (ids, ids)
        pipeline.train_step(batch)
        self.assertTrue(joint.child_optimizers['adamw'].state)
        self.assertTrue(joint.child_optimizers['muon'].state)

    def test_joint_requires_muon(self):
        model = _tiny_motif()
        with self.assertRaises(ValueError):
            _pretrain_pipeline(model, use_muon=False, joint_optimizer=True)

    def test_load_legacy_separate_optimizer_checkpoint(self):
        model = _tiny_motif()
        legacy = _pretrain_pipeline(model, use_muon=True, muon_lr_multiplier=2.0)
        self.assertIn('muon', legacy.optimizers())
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.randn_like(p)
        legacy.optimizers()['backbone'].step()
        legacy.optimizers()['muon'].step()
        legacy._schedulers['backbone'].step()
        legacy._schedulers['muon'].step()
        payload = legacy.state_payload()

        other = _tiny_motif()
        joint_pipe = _pretrain_pipeline(
            other, use_muon=True, joint_optimizer=True, muon_lr_multiplier=2.0)
        joint_pipe._apply_payload(payload)

        joint = joint_pipe.optimizers()['backbone']
        _assert_state_equal(
            joint.child_optimizers['adamw'].state_dict(),
            payload['optimizers']['backbone'])
        _assert_state_equal(
            joint.child_optimizers['muon'].state_dict(),
            payload['optimizers']['muon'])
        self.assertEqual(
            joint_pipe._schedulers['backbone'].last_epoch,
            payload['schedulers']['backbone']['last_epoch'])

        # Next scheduler step keeps progressing with the same ratios.
        for p in other.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        joint_pipe.optimizers()['backbone'].step()
        joint_pipe._schedulers['backbone'].step()
        lrs = [g['lr'] for g in joint.param_groups]
        self.assertAlmostEqual(lrs[2], 2.0 * lrs[0], places=8)


_DIST_WORLD_SIZE = 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _joint_zero_worker(rank: int, port: int) -> None:
    '''Two-rank gloo consistency check for Pretrain joint + ZeRO.'''
    import codon.optim.muon as muon_mod
    muon_mod.muon_kernel_step = _muon_kernel_ref
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank,
        world_size=_DIST_WORLD_SIZE,
    )
    try:
        torch.manual_seed(7)
        model = _tiny_motif()
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        pipe = _pretrain_pipeline(
            model, use_muon=True, joint_optimizer=True,
            distributed_optimizer=True, muon_lr_multiplier=2.0,
            grad_clip_norm=0.0,
        )
        joint = pipe.optimizers()['backbone']
        assert isinstance(joint, JointOptimizer)
        assert all(
            isinstance(child, ZeroRedundancyOptimizer)
            for child in joint.child_optimizers.values()
        )
        # Identical gradients on every rank: ZeRO average == single-process.
        gen = torch.Generator().manual_seed(11)
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.randn(p.shape, generator=gen, dtype=p.dtype)
        joint.step()

        ref_model = _tiny_motif()
        ref_model.load_state_dict(init_sd)
        ref_pipe = _pretrain_pipeline(
            ref_model, use_muon=True, joint_optimizer=True,
            distributed_optimizer=False, muon_lr_multiplier=2.0,
            grad_clip_norm=0.0,
        )
        ref_gen = torch.Generator().manual_seed(11)
        for p in ref_model.parameters():
            if p.requires_grad:
                p.grad = torch.randn(p.shape, generator=ref_gen, dtype=p.dtype)
        ref_pipe.optimizers()['backbone'].step()
        for (name, p), (_, rp) in zip(
            model.named_parameters(), ref_model.named_parameters()
        ):
            torch.testing.assert_close(
                p.detach(), rp.detach(), atol=1e-5, rtol=1e-4,
                msg=f'rank {rank} {name}',
            )

        # Sharded state round-trip: a fresh pipeline continues identically.
        state = joint.state_dict()
        model2 = _tiny_motif()
        pipe2 = _pretrain_pipeline(
            model2, use_muon=True, joint_optimizer=True,
            distributed_optimizer=True, muon_lr_multiplier=2.0,
            grad_clip_norm=0.0,
        )
        model2.load_state_dict(model.state_dict())
        joint2 = pipe2.optimizers()['backbone']
        # Element-mode ZeRO keeps a shadow shard copy of the parameters;
        # sync it from the freshly loaded model before restoring state (this
        # mirrors PretrainPipeline._apply_payload's sync_from_params step).
        joint2.sync_from_params()
        joint2.load_state_dict(state)
        next_gen = torch.Generator().manual_seed(12)
        for p, p2 in zip(model.parameters(), model2.parameters()):
            if p.requires_grad:
                grad = torch.randn(p.shape, generator=next_gen, dtype=p.dtype)
                p.grad = grad
                p2.grad = grad.clone()
        joint.step()
        joint2.step()
        for (name, p), (_, p2) in zip(
            model.named_parameters(), model2.named_parameters()
        ):
            torch.testing.assert_close(
                p.detach(), p2.detach(), atol=1e-5, rtol=1e-4,
                msg=f'reload rank {rank} {name}',
            )
    finally:
        dist.destroy_process_group()


class TestJointOptimizerDistributed(unittest.TestCase):

    def test_joint_optimizer_with_zero_matches_reference(self):
        port = _free_port()
        mp.spawn(
            _joint_zero_worker, args=(port,), nprocs=_DIST_WORLD_SIZE,
            join=True,
        )


if __name__ == '__main__':
    unittest.main()
