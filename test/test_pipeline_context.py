'''Default-value tests for PretrainPipeline's context plan.

Progressive context (Foundation -> Expansion_* -> Stabilization) must be enabled explicitly;
by default the plan collapses into a single target_context stage.
'''
import unittest

import torch


class _FakeTokenizer:
    class _Fast:
        eos_token_id = 0

    fast_tokenizer = _Fast()


class TestContextPlanDefaults(unittest.TestCase):

    def _pipeline(self, progressive: bool):
        from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline

        model = torch.nn.Linear(4, 4)
        config = PretrainConfig(
            compiled=False,
            save_every_steps=0,
            use_progress=False,
            sanity_every_steps=0,
            progressive_context=progressive,
            base_context=8,
            target_context=16,
            global_batch_tokens=64,
        )
        pipeline = PretrainPipeline(model, _FakeTokenizer(), config, device='cpu')
        pipeline._plan = pipeline._build_plan()
        pipeline._total_steps = pipeline._plan.total_steps
        return pipeline

    def test_progressive_context_defaults_off(self):
        from codon.pipeline.pretrain import PretrainConfig

        self.assertFalse(PretrainConfig().progressive_context)

    def test_default_is_single_fixed_stage(self):
        pipeline = self._pipeline(progressive=False)
        plan = pipeline._plan
        self.assertEqual(len(plan.stages), 1)
        stage = plan.stages[0]
        self.assertEqual(stage.name, 'Fixed')
        self.assertEqual(stage.seq_len, 16)
        self.assertEqual(stage.tokens, plan.total_tokens)
        self.assertEqual(plan.total_steps, pipeline.total_steps)
        self.assertGreater(stage.steps, 0)

    def test_progressive_opt_in_keeps_staged_plan(self):
        pipeline = self._pipeline(progressive=True)
        plan = pipeline._plan
        self.assertEqual(len(plan.stages), 2)
        self.assertEqual([s.seq_len for s in plan.stages], [8, 16])
        self.assertEqual(plan.total_steps, pipeline.total_steps)

if __name__ == '__main__':
    unittest.main()
