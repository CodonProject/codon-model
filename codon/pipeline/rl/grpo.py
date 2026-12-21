"""
GRPO Pipeline: Group Relative Policy Optimization (Shao et al., 2024)
with Dr.GRPO / DAPO options.

Data flow:
    prompts -> group rollout (G samples per prompt, Sampler)
    -> reward_fn (one call per step, group-major order)
    -> GRPOLoss.group_advantages (within-group normalisation, static)
    → collate [prompt|response|pad] → no-grad old/ref token logprobs
    -> inner iterations: token-level policy logprobs -> GRPOLoss -> backward

Alignment convention (critical):
    utils.token_logprobs returns [B, T-1], position i = logprob of token i+1.
    Every per-token tensor in this pipeline (old/ref/policy logprobs, token_mask,
    advantages) follows that convention; -100 in labels marks prompt/pad.
"""

from codon import *
from codon.config import field, configclass
from codon.loss.rl.grpo import GRPOLoss
from codon.pipeline.base import BasicPipeline, register_pipeline, Callback
from codon.pipeline.rl.utils import (
    token_logprobs, build_lm_optimizers, rl_state_payload, rl_load_state_payload,
)
from codon.utils.tokens import PackedTokenizer
from codon.model.types.language import CausalLanguageModel
from codon.utils.session import Session, Message, resolve_token_id
from codon.model.sampler import Sampler

import copy
import random
from dataclasses import dataclass
from typing import Optional, Dict, List, Any, Literal, Union
from torch.optim import Optimizer


# =============================================================================
# Config
# =============================================================================

@configclass
class GRPOConfig:
    """GRPO training configuration."""

    # --- Group sampling ---
    group_size: int = field(
        default=8, validator=lambda x: x >= 2,
        description='Completions per prompt (G >= 2, otherwise the group carries no signal)',
    )
    temperature: float = field(default=1.0, validator=lambda x: x > 0)
    batch_size: int = field(
        default=8, validator=lambda x: x > 0,
        description='Prompts per training step',
    )

    # --- Generation ---
    max_new_tokens: int = field(default=512, validator=lambda x: x > 0)
    max_prompt_tokens: int = field(default=1024, validator=lambda x: x > 0)

    # --- Loss (→ GRPOLoss constructor) ---
    clip_epsilon: float = field(default=0.2, validator=lambda x: x > 0)
    clip_epsilon_high: Optional[float] = field(
        default=None,
        description='DAPO clip-higher upper bound; None -> symmetric with clip_epsilon',
    )
    kl_beta: float = field(
        default=0.001, validator=lambda x: x >= 0,
        description='KL-to-reference penalty; 0 disables it (and no ref model is built)',
    )
    kl_estimator: Literal['k1', 'k3', 'none'] = 'k3'
    token_level_norm: bool = field(
        default=True,
        description='Token-level normalisation; False reproduces the old sequence-level behaviour',
    )

    # --- Advantage computation ---
    scale_rewards: bool = field(
        default=True,
        description='False -> Dr.GRPO (mean-only, no within-group std division)',
    )
    reward_std_eps: float = field(default=1e-6)
    drop_zero_variance_groups: bool = field(
        default=True,
        description='DAPO dynamic sampling: groups with identical rewards are not updated',
    )
    mask_truncated_completions: bool = field(
        default=False,
        description='DAPO overlong filtering: mask truncated replies that never emitted EOS',
    )

    # --- Inner optimization ---
    num_iterations: int = field(
        default=1, validator=lambda x: x >= 1,
        description='Inner update count per rollout batch',
    )
    target_kl: float = field(
        default=0.05, validator=lambda x: x >= 0,
        description='approx_kl early-stop threshold (loss module output); 0 disables it',
    )
    learning_rate: float = field(default=1e-6, validator=lambda x: x > 0)
    weight_decay: float = field(default=0.0, validator=lambda x: x >= 0)
    max_grad_norm: float = field(default=1.0, validator=lambda x: x > 0)
    # ZeRO-1 over the dense parameters (requires torch.distributed initialized)
    distributed_optimizer: bool = False
    optimizer_fused: Optional[bool] = None
    # compile the ref branch (less dispatch on CUDA; stays eager on CPU).
    compile_ref: bool = field(default=True)
    use_gradient_checkpointing: bool = True
    disable_dropout: bool = True

    # --- Logging ---
    log_interval: int = field(default=10, validator=lambda x: x > 0)
    print_sample_completions: bool = True
    num_print_samples: int = 1

    # --- Special tokens ---
    pad_token_str: str = '[pad]'
    eos_token_str: str = '[im_end]'

    def __post_init__(self):
        """Cross-field constraints."""
        if self.kl_beta > 0 and self.kl_estimator == 'none':
            raise ValueError(
                'kl_beta > 0 contradicts kl_estimator="none": '
                'either disable kl_beta or pick k1/k3'
            )
        if (self.clip_epsilon_high is not None
                and self.clip_epsilon_high < self.clip_epsilon):
            raise ValueError(
                f'clip_epsilon_high ({self.clip_epsilon_high}) should be >= '
                f'clip_epsilon ({self.clip_epsilon}) - DAPO semantics loosen the upper bound'
            )


# =============================================================================
# Data
# =============================================================================

@dataclass
class Rollout:
    """One generated completion (member of a group)."""
    prompt_ids: List[int]
    response_ids: List[int]
    response_text: str
    truncated: bool            # never emitted EOS (hit max_new_tokens)
    reward: float = 0.0        # filled by reward_fn
    advantage: float = 0.0     # filled by group normalization


# =============================================================================
# Pipeline
# =============================================================================

@register_pipeline('grpo')
class GRPOPipeline(BasicPipeline):
    """
    GRPO training pipeline.

    Components:
    - policy (trainable) / reference (frozen, only if kl_beta > 0)
    - GRPOLoss module (clipped surrogate + KL + group advantages static)
    - token-level logprobs via codon.pipeline.rl.utils.token_logprobs
    - reward_fn contract: one call receives every completion of the step (group-major
      order) and returns an equally long float list - friendly to batch reward models / remote APIs
    """

    def __init__(
        self,
        model: CausalLanguageModel,
        tokenizer: PackedTokenizer,
        reward_fn: Callable[[List[str]], List[float]],
        config: Optional[GRPOConfig] = None,
        reference_model: Optional[CausalLanguageModel] = None,
        loss: Optional[GRPOLoss] = None,
        callbacks: Optional[List[Callback]] = None,
        device: Optional[Union[str, torch.device]] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(device=device, callbacks=callbacks, seed=seed)
        self.config = config or GRPOConfig()
        self.raw_model = model
        self.raw_ref = reference_model
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self._loss = loss               # None → build at setup

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def setup(self) -> None:
        cfg = self.config
        from codon.distributed import init_from_env
        from codon.pipeline.parallel import ep_expert_param_ids
        import torch.distributed as dist
        if not dist.is_initialized():
            init_from_env()

        # --- Policy ---
        self.model = self.raw_model.to_device(str(self.device))
        if cfg.use_gradient_checkpointing:
            self.model.set_checkpoint(True)
        if cfg.disable_dropout:
            self.model.eval()

        # --- Loss module ---
        if self._loss is None:
            self._loss = GRPOLoss(
                clip_epsilon=cfg.clip_epsilon,
                clip_epsilon_high=cfg.clip_epsilon_high,
                kl_beta=cfg.kl_beta,
                kl_estimator=cfg.kl_estimator,
                token_level_norm=cfg.token_level_norm,
            )
        self.loss = self._loss.to(self.device)
        self.loss.smoke_test(self.device)               # fail-fast

        # --- Reference model: only when KL is active ---
        self.need_ref = cfg.kl_beta > 0 and cfg.kl_estimator != 'none'
        if self.need_ref:
            if self.raw_ref is not None:
                self.ref_model = self.raw_ref.to_device(str(self.device))
            else:
                self.ref_model = copy.deepcopy(self.model)  # initial policy
            self.ref_model.eval()
            self.ref_model.set_checkpoint(False)  # no recompute needed under no_grad
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        else:
            self.ref_model = None

        # ref forward only runs under no_grad: compiled into one graph on CUDA (eager on CPU).
        self.ref_logprobs = self._token_logprobs_of
        if self.ref_model is not None and cfg.compile_ref and self.device.type == 'cuda':
            self.ref_logprobs = torch.compile(self._token_logprobs_of, dynamic=True)

        # --- Optimizer (Engram tables -> RowSparseAdam, dense -> fused AdamW) ---
        self._optimizers, self._engram_table_ids = build_lm_optimizers(
            self.model,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            table_weight_decay=0.0,
            distributed_optimizer=cfg.distributed_optimizer,
            grad_clip_norm=cfg.max_grad_norm,
            optimizer_fused=cfg.optimizer_fused,
        )
        self._ep_expert_ids = ep_expert_param_ids(self.model)
        self._zero_manages_clipping = bool(
            cfg.distributed_optimizer and 'main' in self._optimizers
            and hasattr(self._optimizers['main'], 'sync_from_params'))
        self.optimizer = self._optimizers.get('main') or next(iter(self._optimizers.values()))

        # --- Special tokens (resolved by logical name, supporting both A1 [im_end] and A2 <|im_end|> vocabularies) ---
        self.pad_id = resolve_token_id(self.tokenizer, cfg.pad_token_str)
        if self.pad_id is None:
            self.pad_id = 0
        self.eos_id = resolve_token_id(self.tokenizer, cfg.eos_token_str)
        if self.eos_id is None:
            raise ValueError(
                f'eos token {cfg.eos_token_str!r} not found in the tokenizer vocabulary'
            )

    def teardown(self) -> None:
        pass

    def optimizers(self) -> Dict[str, Optimizer]:
        return dict(self._optimizers)

    def iterate_epochs(self, dataset: List[Union[str, List[Message]]]):
        """Yield batches of prompts."""
        from codon.pipeline.rl.utils import shard_batches
        from codon.pipeline.parallel import distributed_rank_world
        pad = distributed_rank_world()[1] > 1
        yield from shard_batches(
            dataset, self.config.batch_size, shuffle=True, pad=pad)

    # ------------------------------------------------------------------ #
    # Rollout
    # ------------------------------------------------------------------ #

    def _build_prompt_ids(self, prompt: Union[str, List[Message]]) -> List[int]:
        session = Session(self.tokenizer)
        messages = (
            [Message(role='user', content=prompt)] if isinstance(prompt, str)
            else prompt
        )
        for msg in messages:
            session.add_message(msg)
        session.add_generation_prompt(
            enable_thinking=False, disable_thinking=False,
        )
        ids = session.input_ids
        if len(ids) > self.config.max_prompt_tokens:
            ids = ids[-self.config.max_prompt_tokens:]   # keep recent
        return ids

    @torch.no_grad()
    def _rollout_group(self, prompt: Union[str, List[Message]]) -> List[Rollout]:
        """Generate one group (G completions) for a single prompt in one batched call."""
        cfg = self.config
        prompt_ids = self._build_prompt_ids(prompt)
        P = len(prompt_ids)
        input_tensor = torch.tensor(
            [prompt_ids] * cfg.group_size, dtype=torch.long, device=self.device,
        )
        sampler = Sampler(temperature=cfg.temperature)

        # one batched generate instead of G sequential calls: the decode step is
        # GPU-bound, so sharing the kernel launches across the group is nearly free.
        generated = self.model.generate(
            input_ids=input_tensor,
            max_new_tokens=cfg.max_new_tokens,
            sampler=sampler,
            eos_token_id=self.eos_id,
        )
        rollouts: List[Rollout] = []
        for row in range(cfg.group_size):
            resp = generated[row, P:].tolist()
            truncated = True
            try:
                eos_pos = resp.index(self.eos_id)
                resp = resp[:eos_pos + 1]
                truncated = False
            except ValueError:
                pass                          # no EOS → hit length limit
            if not resp:
                resp, truncated = [self.eos_id], True

            rollouts.append(Rollout(
                prompt_ids=list(prompt_ids),
                response_ids=resp,
                response_text=self.tokenizer.decode(
                    resp, skip_special_tokens=True,
                ),
                truncated=truncated,
            ))
        return rollouts

    # ------------------------------------------------------------------ #
    # Collation
    # ------------------------------------------------------------------ #

    def _collate(
        self,
        rollouts: List[Rollout],
        adv_flat: torch.Tensor,            # [B] per-sequence advantages
    ) -> Dict[str, Any]:
        """
        Collate kept rollouts into padded tensors.

        Layout: [prompt | response | pad]; response positions trainable.
        All per-token tensors use the [B, T-1] shifted convention of
        utils.token_logprobs (position i ↔ token i+1).
        """
        B = len(rollouts)
        T_max = max(len(r.prompt_ids) + len(r.response_ids) for r in rollouts)

        # Build on CPU, then move the whole padded batch in one transfer.
        input_ids = torch.full((B, T_max), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, T_max), dtype=torch.long)
        labels = torch.full((B, T_max), -100, dtype=torch.long)
        truncated = torch.zeros(B, dtype=torch.bool)

        for i, r in enumerate(rollouts):
            P, n = len(r.prompt_ids), len(r.response_ids)
            L = P + n
            input_ids[i, :L] = torch.tensor(r.prompt_ids + r.response_ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, P:L] = torch.tensor(r.response_ids, dtype=torch.long)
            truncated[i] = r.truncated

        # Trainable mask in shifted space: labels[:, 1:] != -100
        token_mask = (labels[:, 1:] != -100).float()          # [B, T-1]
        if self.config.mask_truncated_completions:
            token_mask = token_mask * (~truncated).unsqueeze(-1).float()

        # Broadcast per-sequence advantage to token level
        adv_tok = adv_flat.to(self.device).unsqueeze(-1).expand_as(token_mask)

        out = {
            'input_ids': input_ids.to(self.device),
            'attention_mask': attention_mask.to(self.device),
            'labels': labels.to(self.device),
            'token_mask': token_mask.to(self.device),
            'advantages': adv_tok,
        }
        return out

    # ------------------------------------------------------------------ #
    # Token logprobs — delegated to utils (thin adapter)
    # ------------------------------------------------------------------ #

    def _token_logprobs_of(
        self,
        model: CausalLanguageModel,
        batch: Dict[str, Any],
    ) -> torch.Tensor:
        """
        Forward + per-token logprobs [B, T-1].

        Grad mode inherits the caller: the policy branch in train_step carries gradients,
        old/ref branches sit under no_grad - adapters stay pass-through.
        """
        out = model.forward(
            input_ids=batch['input_ids'],
            mask=batch['attention_mask'].float(),
        )
        tok_lp, _ = token_logprobs(out.logits, batch['labels'])
        return tok_lp

    # ------------------------------------------------------------------ #
    # Train step
    # ------------------------------------------------------------------ #

    def train_step(self, batch: List[Union[str, List[Message]]]) -> Dict[str, float]:
        """
        One GRPO iteration:
        rollout → rewards → group advantages → collate → inner iterations
        """
        cfg = self.config
        G = cfg.group_size
        if not batch:
            return {'skipped': 1.0}

        # --- Phase 1: rollout (group-major flat order) ---
        rollouts: List[Rollout] = []
        for prompt in batch:
            rollouts.extend(self._rollout_group(prompt))
        num_groups = len(batch)

        # --- Phase 2: rewards - one reward_fn call over all completions ---
        rewards = self.reward_fn([r.response_text for r in rollouts])
        assert len(rewards) == len(rollouts), (
            f'reward_fn returned {len(rewards)} rewards for '
            f'{len(rollouts)} completions'
        )
        for r, rw in zip(rollouts, rewards):
            r.reward = float(rw)

        group_rewards = torch.tensor(
            [r.reward for r in rollouts], dtype=torch.float32,
        ).view(num_groups, G)

        reward_mean, reward_std, reward_max, reward_min = torch.stack([
            group_rewards.mean(), group_rewards.std(),
            group_rewards.max(), group_rewards.min(),
        ]).tolist()
        reward_stats = {
            'reward/mean': reward_mean,
            'reward/std': reward_std,
            'reward/max': reward_max,
            'reward/min': reward_min,
            'response_len/mean': float(
                sum(len(r.response_ids) for r in rollouts) / len(rollouts)
            ),
        }

        # --- Phase 3: zero-variance filter + group advantages ---
        if cfg.drop_zero_variance_groups:
            keep_mask = group_rewards.std(dim=-1) > cfg.reward_std_eps
        else:
            keep_mask = torch.ones(num_groups, dtype=torch.bool)
        kept_groups = int(keep_mask.sum())

        kept_rollouts: List[Rollout] = []
        for gi in range(num_groups):
            if keep_mask[gi]:
                kept_rollouts.extend(rollouts[gi * G:(gi + 1) * G])
        # Under any data-parallel group, ranks that skip while others step would
        # deadlock collective ops (DDP allreduce, ZeRO/EP all-to-all). Ranks with
        # no kept group still run the same number of optimizer iterations as a
        # zero-loss participant (token_mask all zeros); if no rank has a kept
        # group, every rank skips the update instead.
        import torch.distributed as dist
        lockstep = (dist.is_available() and dist.is_initialized()
                    and dist.get_world_size() > 1)
        dummy_step = False
        if lockstep:
            has_work = torch.tensor(1 if kept_groups > 0 else 0, device=self.device)
            dist.all_reduce(has_work, op=dist.ReduceOp.MAX)
            any_work = int(has_work.item()) > 0
        else:
            any_work = kept_groups > 0
        if kept_groups == 0:
            if not any_work:
                # every group (on every rank) has zero variance: skip the update (DAPO dynamic sampling)
                return {
                    **reward_stats,
                    'groups/kept': 0.0,
                    'groups/total': float(num_groups),
                    'skipped': 1.0,
                }
            dummy_step = True

        if dummy_step:
            kept_rollouts = list(rollouts[:G])
            for r in kept_rollouts:
                r.advantage = 0.0
            adv_flat = torch.zeros(len(kept_rollouts), dtype=torch.float32)
        else:
            for r, a in zip(kept_rollouts,
                            GRPOLoss.group_advantages(
                                group_rewards[keep_mask],
                                eps=cfg.reward_std_eps,
                                scale=cfg.scale_rewards,
                            ).reshape(-1).tolist()):
                r.advantage = a
            adv_flat = torch.tensor(
                [r.advantage for r in kept_rollouts], dtype=torch.float32,
            )

        # --- Phase 4: collate + ref logprobs ---
        # old_logprobs equal the first policy forward of this step (detached), so
        # num_iterations=1 ratio is exactly 1 without a separate no-grad forward.
        bt = self._collate(kept_rollouts, adv_flat)
        if dummy_step:
            bt['token_mask'] = torch.zeros_like(bt['token_mask'])
        with torch.no_grad():
            ref_lp = (
                self.ref_logprobs(self.ref_model, bt)
                if self.ref_model is not None else None
            )

        # --- Phase 5: inner iterations (KL-gated) ---
        it_metrics: List[Dict[str, float]] = []
        iterations_run = 0
        old_lp = None
        for _ in range(cfg.num_iterations):
            new_lp = self._token_logprobs_of(self.model, bt)   # with grad
            if old_lp is None:
                old_lp = new_lp.detach()

            loss_out = self.loss(
                policy_logprobs=new_lp,
                old_logprobs=old_lp,
                advantages=bt['advantages'],
                token_mask=bt['token_mask'],
                ref_logprobs=ref_lp,
            )

            loss_out.loss.backward()
            from codon.pipeline.parallel import (
                scale_ep_expert_grads, scale_sharded_table_grads)
            scale_sharded_table_grads(self.model)
            if cfg.distributed_optimizer:
                scale_ep_expert_grads(self.model, self._ep_expert_ids)
            if getattr(self, '_zero_manages_clipping', False):
                ep_params = [p for p in self.model.parameters()
                             if p.requires_grad and id(p) in self._ep_expert_ids]
                if ep_params:
                    torch.nn.utils.clip_grad_norm_(ep_params, cfg.max_grad_norm)
            else:
                dense = [p for p in self.model.parameters()
                         if p.requires_grad and id(p) not in self._engram_table_ids]
                if dense:
                    torch.nn.utils.clip_grad_norm_(dense, cfg.max_grad_norm)
            for opt in self._optimizers.values():
                opt.step()
                opt.zero_grad()
            iterations_run += 1
            it_metrics.append(loss_out.metrics)

            # KL early stop: consumes the loss module's approx_kl, the pipeline computes no KL itself
            if cfg.target_kl > 0:
                locally_stopped = (
                    loss_out.metrics['approx_kl'] > 1.5 * cfg.target_kl)
                if lockstep:
                    stop_flag = torch.tensor(
                        [1.0 if locally_stopped else 0.0], device=self.device)
                    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                    locally_stopped = bool(stop_flag.item())
                if locally_stopped:
                    break

        # --- Aggregate inner-iteration metrics ---
        # Accumulate on device and materialise all means with one host sync
        # instead of calling float(v) per metric per inner iteration.
        agg: Dict[str, torch.Tensor] = {}
        for m in it_metrics:
            for k, v in m.items():
                t = (v.detach() if isinstance(v, torch.Tensor)
                     else torch.tensor(float(v)))
                t = t.to(device=self.device, dtype=torch.float32)
                agg[k] = agg[k] + t if k in agg else t
        n_it = max(len(it_metrics), 1)
        if agg:
            names = list(agg.keys())
            values = torch.stack([agg[k] / n_it for k in names]).cpu().tolist()
            agg_float = {k: float(v) for k, v in zip(names, values)}
        else:
            agg_float = {}

        metrics = {
            **reward_stats,
            'groups/kept': float(kept_groups),
            'groups/total': float(num_groups),
            'iterations_run': float(iterations_run),
            'lr': self.optimizer.param_groups[0]['lr'],
            **agg_float,
        }

        if (cfg.print_sample_completions
                and self.state.global_step % cfg.log_interval == 0):
            self._print_samples(rollouts, num_groups)
        return metrics

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def evaluate(
        self,
        dataset: Optional[List[Union[str, List[Message]]]] = None,
    ) -> Dict[str, float]:
        """
        Held-out prompts: mean reward + within-group std + response length.

        eval/reward_std_within_group -> 0 means policy collapse (no within-group variation,
        normalisation carries no signal) - a GRPO-specific health metric.
        """
        if not dataset:
            return {}
        all_rewards: List[float] = []
        all_lens: List[int] = []
        group_stds: List[float] = []
        for prompt in dataset:
            group = self._rollout_group(prompt)
            rs = [float(x) for x in self.reward_fn(
                [r.response_text for r in group],
            )]
            all_rewards.extend(rs)
            all_lens.extend(len(r.response_ids) for r in group)
            t = torch.tensor(rs, dtype=torch.float32)
            group_stds.append(float(t.std()) if len(rs) > 1 else 0.0)
        n = max(len(all_rewards), 1)
        return {
            'eval/reward': sum(all_rewards) / n,
            'eval/reward_std_within_group': (
                sum(group_stds) / max(len(group_stds), 1)
            ),
            'eval/response_len': sum(all_lens) / max(len(all_lens), 1),
        }

    # ------------------------------------------------------------------ #
    # Debug: single-group inspection (hunting reward hacking)
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def inspect_group(
        self,
        prompt: Union[str, List[Message]],
    ) -> Dict[str, Any]:
        """
        Full-group report for one prompt: reward, normalised advantage and text of each completion.
        First stop for locating reward hacking (high reward, degraded text).
        """
        if not self._setup_done:
            self.setup()
        cfg = self.config
        group = self._rollout_group(prompt)
        rs = [float(x) for x in self.reward_fn(
            [r.response_text for r in group],
        )]
        for r, rw in zip(group, rs):
            r.reward = rw
        adv = GRPOLoss.group_advantages(
            torch.tensor(rs, dtype=torch.float32).unsqueeze(0),
            eps=cfg.reward_std_eps,
            scale=cfg.scale_rewards,
        ).squeeze(0)
        return {
            'rewards': rs,
            'advantages': adv.tolist(),
            'completions': [
                {
                    'reward': r.reward,
                    'advantage': float(a),
                    'truncated': r.truncated,
                    'len': len(r.response_ids),
                    'text': r.response_text,
                }
                for r, a in zip(group, adv)
            ],
        }

    # ------------------------------------------------------------------ #
    # Checkpoint
    # ------------------------------------------------------------------ #

    def state_payload(self) -> Dict[str, Any]:
        return rl_state_payload(self)

    def load_state_payload(self, payload: Dict[str, Any]) -> None:
        rl_load_state_payload(self, payload)

    # ------------------------------------------------------------------ #
    # Sample printing
    # ------------------------------------------------------------------ #

    def _print_samples(self, rollouts: List[Rollout], num_groups: int) -> None:
        """Print the group with the largest reward spread: best vs worst completion."""
        cfg = self.config
        if not rollouts:
            return
        G = cfg.group_size
        best_g, best_spread = 0, float('-inf')
        for gi in range(num_groups):
            rs = [r.reward for r in rollouts[gi * G:(gi + 1) * G]]
            spread = max(rs) - min(rs)
            if spread > best_spread:
                best_spread, best_g = spread, gi
        group = rollouts[best_g * G:(best_g + 1) * G]
        winner = max(group, key=lambda r: r.reward)
        loser = min(group, key=lambda r: r.reward)
        print(f"\n[group sample | spread={best_spread:.2f}]")
        print(f"  best  r={winner.reward:+.2f}: {winner.response_text[:150]}")
        print(f"  worst r={loser.reward:+.2f}: {loser.response_text[:150]}")
