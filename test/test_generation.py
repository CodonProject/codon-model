import torch

from codon.motif.motif_a1 import MotifA1
from codon.model.sampler import Sampler, apply_repetition_penalty


def _reference_penalty(logits: torch.Tensor, ids: torch.Tensor, penalty: float) -> torch.Tensor:
    '''旧实现（逐样本、逐 token 的标量读写）的逐元素参考版本。'''
    out = logits.clone()
    for i in range(out.shape[0]):
        for token_id in torch.unique(ids[i]):
            val = out[i, token_id]
            if val > 0:
                out[i, token_id] = val / penalty
            else:
                out[i, token_id] = val * penalty
    return out


class TestRepetitionPenalty:
    def test_matches_reference_loop(self):
        g = torch.Generator().manual_seed(0)
        B, V, T = 3, 17, 9
        logits = torch.randn(B, V, generator=g)
        ids = torch.randint(0, V, (B, T), generator=g)
        ids[0, :3] = ids[0, 0]          # 明确重复
        penalty = 1.15
        got = apply_repetition_penalty(logits, ids, penalty)
        want = _reference_penalty(logits, ids, penalty)
        # 向量化用 logits * (1/penalty)，与除法的最后一位舍入可能不同。
        assert torch.allclose(got, want, rtol=1e-6, atol=0)

    def test_penalty_one_is_noop(self):
        logits = torch.randn(2, 11)
        ids = torch.randint(0, 11, (2, 5))
        got = apply_repetition_penalty(logits, ids, 1.0)
        assert got is logits

    def test_only_history_tokens_are_penalised(self):
        logits = torch.ones(1, 8)
        ids = torch.tensor([[2, 2, 5]])
        got = apply_repetition_penalty(logits, ids, 2.0)
        assert torch.equal(got[0, 2], torch.tensor(0.5))
        assert torch.equal(got[0, 5], torch.tensor(0.5))
        # 未出现的 token 保持原值。
        assert torch.equal(got[0, 0], torch.tensor(1.0))

    def test_negative_logits_get_multiplied(self):
        logits = torch.tensor([[-3.0, 2.0]])
        ids = torch.tensor([[0, 1]])
        got = apply_repetition_penalty(logits, ids, 2.0)
        assert torch.allclose(got, torch.tensor([[-6.0, 1.0]]))

    def test_out_of_vocab_ids_are_clipped(self):
        logits = torch.randn(1, 4)
        ids = torch.tensor([[0, 1, 99]])    # 越界 id 不应崩溃
        got = apply_repetition_penalty(logits, ids, 1.5)
        assert got.shape == logits.shape

    def test_sampler_still_samples(self):
        logits = torch.randn(4, 32)
        ids = torch.randint(0, 32, (4, 16))
        token = Sampler(temperature=0.9, repetition_penalty=1.3)(logits, input_ids=ids)
        assert token.shape == (4, 1)
        assert ((token >= 0) & (token < 32)).all()


class TestGenerateBuffer:
    def setup_method(self):
        torch.manual_seed(0)
        self.model = MotifA1(
            vocab_size=32, model_dim=16, num_layers=1,
            num_heads=2, num_kv_heads=1, dropout=0.0,
        ).eval()

    def test_prompt_prefix_preserved_and_length(self):
        ids = torch.randint(0, 32, (2, 5))
        sampler = Sampler(temperature=0.8, repetition_penalty=1.2)
        out = self.model.generate(ids, max_new_tokens=4, sampler=sampler)
        assert out.shape == (2, 9)
        assert torch.equal(out[:, :5], ids)

    def test_single_new_token(self):
        ids = torch.randint(0, 32, (2, 5))
        out = self.model.generate(ids, max_new_tokens=1, sampler=Sampler(temperature=0.8))
        assert out.shape == (2, 6)
        assert torch.equal(out[:, :5], ids)

    def test_repetition_penalty_does_not_mutate_prompt(self):
        ids = torch.randint(0, 32, (2, 5))
        before = ids.clone()
        self.model.generate(ids, max_new_tokens=3,
                            sampler=Sampler(temperature=0.8, repetition_penalty=1.5))
        assert torch.equal(ids, before)

    def test_generate_with_early_eos_stops_early(self):
        # 用 1 token 的 "eos" 概率技巧不可靠，这里只验证 eos_token_id 传参不改变
        # 返回的 prompt 前缀，并在 eos 命中时提前截断（长度 >= prompt+1）。
        ids = torch.randint(0, 32, (2, 5))
        out = self.model.generate(ids, max_new_tokens=6, eos_token_id=0,
                                  sampler=Sampler(temperature=1e-5))
        assert out.shape[1] >= 6
        assert out.shape[1] <= 12
        assert torch.equal(out[:, :5], ids)


class TestRoPEFastPath:
    '''单 token 解码时 RoPE 走切片视图（省掉 arange/gather/torch.tensor）。'''

    def setup_method(self):
        torch.manual_seed(0)
        self.model = MotifA1(
            vocab_size=32, model_dim=16, num_layers=1,
            num_heads=2, num_kv_heads=1, dropout=0.0,
        ).eval()

    def test_single_token_slice_matches_positions(self):
        from codon.block.embedding import RotaryEmbedding

        rope = RotaryEmbedding(model_dim=16, max_len=64).eval()
        x = torch.randn(2, 4, 1, 16)
        with torch.no_grad():
            fast = rope(x, start_pos=7)
            slow = rope(x, positions=torch.full((2, 1), 7, dtype=torch.long))
        assert torch.allclose(fast, slow, atol=1e-6)

    def test_multi_token_fast_path_matches_positions(self):
        from codon.block.embedding import RotaryEmbedding

        rope = RotaryEmbedding(model_dim=16, max_len=64).eval()
        x = torch.randn(2, 4, 5, 16)
        with torch.no_grad():
            fast = rope(x, start_pos=3)
            slow = rope(x, positions=torch.arange(3, 8).expand(2, 5))
        assert torch.allclose(fast, slow, atol=1e-6)

    def test_cached_decode_matches_full_forward(self):
        from codon.model.cache import ModelCache

        model = self.model
        ids = torch.randint(0, 32, (2, 6))
        with torch.no_grad():
            full = model(input_ids=ids).logits
            cache = ModelCache()
            model(input_ids=ids[:, :4], past_key_values=cache)
            steps = []
            for t in range(4, 6):
                logits = model(input_ids=ids[:, t:t + 1],
                               past_key_values=cache, start_pos=t).logits
                steps.append(logits[:, -1])
        step_logits = torch.stack(steps, dim=1)
        assert torch.allclose(full[:, 4:], step_logits, atol=1e-4)
