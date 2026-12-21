"""
DPO Pipeline: Direct Preference Optimization (Rafailov et al., 2023)
with IPO / cDPO variants, optional NLL anchoring, length normalization.

Data flow:
    PreferencePair -> Session formatting -> padded batch
    -> policy/reference forwards x (chosen/rejected)
    -> utils.sequence_logprob -> DPOLoss (pure objective) -> backward
"""

from codon import *
from codon.config import field, configclass
from codon.loss.rl.dpo import DPOLoss
from codon.pipeline.base import BasicPipeline, register_pipeline, Callback
from codon.pipeline.rl.utils import (
    token_logprobs, sequence_logprob, build_lm_optimizers,
    rl_state_payload, rl_load_state_payload,
)
from codon.utils.tokens import PackedTokenizer
from codon.model.types.language import CausalLanguageModel
from codon.utils.session import Session, Message, resolve_token_id

import copy
import random
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any, Literal
from torch.optim import Optimizer


# =============================================================================
# Config
# =============================================================================

@configclass
class DPOConfig:
    """DPO training configuration."""

    # --- Loss variant ---
    loss_type: Literal['dpo', 'ipo', 'cdpo'] = 'dpo'
    beta: float = field(
        default=0.1,
        validator=lambda x: x > 0,
        description='Inverse temperature β for implicit reward scaling',
    )

    # --- Variant-specific ---
    ipo_tau: float = field(
        default=0.1, validator=lambda x: x > 0,
        description='IPO regularization strength (loss_type="ipo")',
    )
    cdpo_epsilon: float = field(
        default=0.05, validator=lambda x: 0 <= x < 0.5,
        description='cDPO label-noise tolerance (loss_type="cdpo")',
    )

    # --- NLL anchor on chosen ---
    nll_alpha: float = field(
        default=0.0, validator=lambda x: x >= 0,
        description='SFT anchor weight on chosen; 0 disables',
    )

    # --- Sequence handling ---
    max_prompt_tokens: int = field(default=1024, validator=lambda x: x > 0)
    max_completion_tokens: int = field(default=1280, validator=lambda x: x > 0)
    truncate_side: Literal['left', 'right'] = 'left'
    length_normalized: bool = field(
        default=False,
        description='Per-token logprobs (length-bias mitigation)',
    )

    # --- Batching / training ---
    batch_size: int = field(default=8, validator=lambda x: x > 0)
    eval_chunk_size: int = field(default=16, validator=lambda x: x > 0)
    learning_rate: float = field(default=5e-7, validator=lambda x: x > 0)
    weight_decay: float = field(default=0.0, validator=lambda x: x >= 0)
    max_grad_norm: float = field(default=1.0, validator=lambda x: x > 0)
    # ZeRO-1 over the dense parameters (requires torch.distributed initialized)
    distributed_optimizer: bool = False
    optimizer_fused: Optional[bool] = None
    # compile the ref branch (less dispatch on CUDA; stays eager on CPU).
    compile_ref: bool = field(default=True)
    use_gradient_checkpointing: bool = True
    disable_dropout: bool = True

    # --- Logging / diagnostics ---
    log_interval: int = field(default=10, validator=lambda x: x > 0)
    print_samples: bool = True
    num_print_samples: int = 1
    lowprob_threshold: float = field(
        default=-10.0,
        description='Token logprob below this counts as near-zero-prob '
                    '(degeneration monitor)',
    )

    # --- Special tokens ---
    pad_token_str: str = '<|pad|>'
    eos_token_str: str = '<|im_end|>'

    def __post_init__(self):
        """Cross-field constraints."""
        if self.loss_type == 'ipo' and self.ipo_tau <= 0:
            raise ValueError(
                f'ipo_tau must be > 0 when loss_type == "ipo", '
                f'got {self.ipo_tau}'
            )
        if self.loss_type == 'cdpo' and not (0 <= self.cdpo_epsilon < 0.5):
            raise ValueError(
                f'cdpo_epsilon must be in [0, 0.5), got {self.cdpo_epsilon}'
            )


# =============================================================================
# Data
# =============================================================================

@dataclass
class PreferencePair:
    """One preference example: prompt + chosen/rejected completions."""
    prompt: List[Message]
    chosen: List[Message]
    rejected: List[Message]


# =============================================================================
# Pipeline
# =============================================================================

@register_pipeline('dpo')
class DPOPipeline(BasicPipeline):
    """
    DPO training pipeline.

    Components:
    - policy (trainable) / reference (frozen, no_grad) models
    - DPOLoss module (dpo / ipo / cdpo + NLL anchor + length norm)
    - Session-based sequence formatting, padding-aware batches
    - logprob extraction delegated to codon.pipeline.rl.utils
    """

    def __init__(
        self,
        model: CausalLanguageModel,
        tokenizer: PackedTokenizer,
        config: Optional[DPOConfig] = None,
        reference_model: Optional[CausalLanguageModel] = None,
        loss: Optional[DPOLoss] = None,
        callbacks: Optional[List[Callback]] = None,
        device: Optional[Union[str, torch.device]] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(device=device, callbacks=callbacks, seed=seed)
        self.config = config or DPOConfig()
        self.raw_model = model
        self.raw_ref = reference_model      # None → deepcopy policy at setup
        self.tokenizer = tokenizer
        self._loss = loss                   # None → build at setup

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

        # --- Reference: clone of the INITIAL policy (DPO semantics: ref = SFT init) ---
        if self.raw_ref is not None:
            self.ref_model = self.raw_ref.to_device(str(self.device))
        else:
            self.ref_model = copy.deepcopy(self.model)
        self.ref_model.set_checkpoint(False)  # no recompute needed under no_grad
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        # ref forward is 2 of 4 forwards per step and needs no gradients: compiled into one graph on CUDA.
        self.ref_branch = self._branch_logprobs
        if cfg.compile_ref and self.device.type == 'cuda':
            self.ref_branch = torch.compile(self._branch_logprobs, dynamic=True)

        # --- Loss module ---
        if self._loss is None:
            self._loss = DPOLoss(
                beta=cfg.beta,
                loss_type=cfg.loss_type,
                ipo_tau=cfg.ipo_tau,
                cdpo_epsilon=cfg.cdpo_epsilon,
                nll_alpha=cfg.nll_alpha,
                length_normalized=cfg.length_normalized,
            )
        self.loss = self._loss.to(self.device)
        self.loss.smoke_test(self.device)           # fail-fast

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
        # legacy compatibility: the loss module / logging read param_groups[0]['lr']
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

    def iterate_epochs(self, dataset: List[PreferencePair]):
        """Yield batches of PreferencePair (base train() treats items as batches)."""
        from codon.pipeline.rl.utils import shard_batches
        from codon.pipeline.parallel import distributed_rank_world
        pad = distributed_rank_world()[1] > 1
        yield from shard_batches(
            dataset, self.config.batch_size, shuffle=True, pad=pad)

    # ------------------------------------------------------------------ #
    # Sequence construction (Session-based)
    # ------------------------------------------------------------------ #

    def _build_prompt_ids(self, prompt: List[Message]) -> List[int]:
        """Prompt → token ids with generation header (masked in loss)."""
        session = Session(self.tokenizer)
        for msg in prompt:
            session.add_message(msg)
        session.add_generation_prompt(
            enable_thinking=False, disable_thinking=False,
        )
        ids = session.input_ids
        if len(ids) > self.config.max_prompt_tokens:
            if self.config.truncate_side == 'left':
                ids = ids[-self.config.max_prompt_tokens:]   # keep recent
            else:
                ids = ids[:self.config.max_prompt_tokens]
        return ids

    def _build_completion_ids(self, completion: List[Message]) -> List[int]:
        """Assistant completion → token ids (loss-trainable)."""
        session = Session(self.tokenizer)
        for msg in completion:
            session.add_message(msg)
        ids = session.input_ids
        if len(ids) > self.config.max_completion_tokens:
            ids = ids[:self.config.max_completion_tokens]    # keep beginning
        return ids

    def _make_batch(
        self,
        pairs: List[PreferencePair],
        which: Literal['chosen', 'rejected'],
    ) -> Dict[str, Any]:
        """
        Collate prompt+completion into padded tensors for one branch.

        Layout: [prompt | completion | pad]; completion positions trainable
        (labels != -100), prompt/pad positions masked (labels == -100).
        """
        seqs, prompt_lens, completion_lens = [], [], []
        for pair in pairs:
            p_ids = self._build_prompt_ids(pair.prompt)
            c_ids = self._build_completion_ids(
                pair.chosen if which == 'chosen' else pair.rejected
            )
            seqs.append(p_ids + c_ids)
            prompt_lens.append(len(p_ids))
            completion_lens.append(len(c_ids))

        B = len(seqs)
        T_max = max(len(s) for s in seqs)

        # Build on CPU, then move the whole padded batch in one transfer.
        input_ids = torch.full((B, T_max), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, T_max), dtype=torch.long)
        labels = torch.full((B, T_max), -100, dtype=torch.long)

        for i, (seq, pl, cl) in enumerate(zip(seqs, prompt_lens, completion_lens)):
            L = pl + cl
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, pl:L] = torch.tensor(seq[pl:], dtype=torch.long)

        return {
            'input_ids': input_ids.to(self.device),
            'attention_mask': attention_mask.to(self.device),
            'labels': labels.to(self.device),
            'prompt_lens': prompt_lens,
            'completion_lens': completion_lens,
        }

    # ------------------------------------------------------------------ #
    # Logprob extraction — delegated to utils
    # ------------------------------------------------------------------ #

    def _branch_logprobs(
        self,
        model: CausalLanguageModel,
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One model forward → branch statistics.

        Returns:
            seq_lp:  [B]   — summed sequence logprobs (DPO quantity)
            ntok:    [B]   — trainable token counts
            tok_lp:  [B, T-1] — per-token logprobs (diagnostics)
            mask:    [B, T-1] — trainable mask
        """
        out = model.forward(
            input_ids=batch['input_ids'],
            mask=batch['attention_mask'].float(),
        )
        seq_lp, mask, tok_lp = sequence_logprob(out.logits, batch['labels'])
        ntok = mask.sum(dim=-1).clamp(min=1)
        return seq_lp, ntok, tok_lp, mask

    # ------------------------------------------------------------------ #
    # Train step
    # ------------------------------------------------------------------ #

    def train_step(self, batch: List[PreferencePair]) -> Dict[str, float]:
        """One optimization iteration over a batch of PreferencePairs."""
        cfg = self.config

        chosen_batch = self._make_batch(batch, 'chosen')
        rejected_batch = self._make_batch(batch, 'rejected')

        # --- Policy forward (grad) ---
        pc_lp, pc_ntok, _, _ = self._branch_logprobs(self.model, chosen_batch)
        pr_lp, pr_ntok, _, _ = self._branch_logprobs(self.model, rejected_batch)

            # --- Reference forward (no grad; uses the compiled ref branch on CUDA) ---
        with torch.no_grad():
            rc_lp, _, _, _ = self.ref_branch(self.ref_model, chosen_batch)
            rr_lp, _, _, _ = self.ref_branch(self.ref_model, rejected_batch)

        # --- Loss module (pure objective) ---
        loss_out = self.loss(
            policy_chosen_logprobs=pc_lp,
            policy_rejected_logprobs=pr_lp,
            ref_chosen_logprobs=rc_lp,
            ref_rejected_logprobs=rr_lp,
            chosen_token_counts=pc_ntok,
            rejected_token_counts=pr_ntok,
        )

        # --- Backward + optimize (clip only touches dense params; tables are sparse) ---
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

        metrics = dict(loss_out.metrics)
        metrics['lr'] = self.optimizer.param_groups[0]['lr']

        if (cfg.print_samples
                and self.state.global_step % cfg.log_interval == 0):
            self._print_samples(batch)
        return metrics

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def evaluate(
        self, dataset: Optional[List[PreferencePair]] = None,
    ) -> Dict[str, float]:
        """
        Validation metrics on held-out pairs:
        - eval/loss, eval/accuracy: standard loss module output
        - eval/chosen_nll: monitors a known DPO failure mode - chosen likelihood collapsing
          together with rejected keeps this value rising (Rafailov et al. §5.2, Pal et al. 2024)
        - eval/lowprob_frac: share of near-zero-probability chosen tokens (degeneration indicator)
        """
        if not dataset:
            return {}
        cfg = self.config
        self.model.eval()

        loss_sum = acc_sum = 0.0
        nll_parts, lowprob_parts = [], []
        n = 0

        for i in range(0, len(dataset), cfg.eval_chunk_size):
            pairs = dataset[i:i + cfg.eval_chunk_size]
            cb = self._make_batch(pairs, 'chosen')
            rb = self._make_batch(pairs, 'rejected')

            pc_lp, pc_ntok, pc_tok, pc_mask = self._branch_logprobs(self.model, cb)
            pr_lp, pr_ntok, _, _ = self._branch_logprobs(self.model, rb)
            rc_lp, _, _, _ = self.ref_branch(self.ref_model, cb)
            rr_lp, _, _, _ = self.ref_branch(self.ref_model, rb)

            out = self.loss(
                pc_lp, pr_lp, rc_lp, rr_lp, pc_ntok, pr_ntok,
            )

            # Token-level diagnostics on chosen (from _branch_logprobs'
            # tok_lp/mask, no extra forward)
            chosen_nll = -(pc_tok.sum() / pc_mask.sum().clamp(min=1))
            lowprob = (((pc_tok < cfg.lowprob_threshold) & (pc_mask > 0)).sum()
                       / pc_mask.sum().clamp(min=1))

            w = len(pairs)
            loss_sum += out.loss.item() * w
            acc_sum += out.metrics['rewards/accuracy'] * w
            nll_parts.append(chosen_nll.detach().float() * w)
            lowprob_parts.append(lowprob.detach().float() * w)
            n += w

        denom = max(n, 1)
        if nll_parts:
            nll_sum, lowprob_sum = (
                torch.stack([torch.stack(nll_parts).sum(),
                             torch.stack(lowprob_parts).sum()]).tolist()
            )
        else:
            nll_sum = lowprob_sum = 0.0
        return {
            'eval/loss': loss_sum / denom,
            'eval/accuracy': acc_sum / denom,
            'eval/chosen_nll': nll_sum / denom,
            'eval/lowprob_frac': lowprob_sum / denom,
        }

    # ------------------------------------------------------------------ #
    # Debug: per-token inspection (uses token_logprobs)
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def inspect_pair(
        self,
        pair: PreferencePair,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Per-token logprob report for a single pair.

        Shows which tokens carry the probability mass in chosen and which
        get crushed in rejected — token-level granularity requires
        utils.token_logprobs (sequence sums come from inspect's own forward).
        """
        if not self._setup_done:
            self.setup()

        report: Dict[str, Any] = {}
        for name in ('chosen', 'rejected'):
            b = self._make_batch([pair], name)
            out = self.model.forward(
                input_ids=b['input_ids'],
                mask=b['attention_mask'].float(),
            )
            tok_lp, mask = token_logprobs(out.logits, b['labels'])
            valid = tok_lp[mask.bool()]
            report[name] = {
                'seq_logprob': float(valid.sum()) if valid.numel() else 0.0,
                'mean_token_logprob': (
                    float(valid.mean()) if valid.numel() else 0.0
                ),
                'worst_tokens': self._worst_tokens(b, tok_lp, mask, top_k),
            }
        return report

    def _worst_tokens(
        self,
        batch: Dict[str, Any],
        tok_lp: torch.Tensor,       # [1, T-1]
        mask: torch.Tensor,         # [1, T-1]
        k: int,
    ) -> List[Dict[str, Any]]:
        """k lowest-logprob tokens (shifted alignment: tok_lp[:,t-1] <-> ids[:,t])."""
        n_valid = int(mask.sum())
        if n_valid == 0:
            return []
        vals, idx = torch.topk(
            tok_lp.flatten(), k=min(k, n_valid), largest=False,
        )
        result = []
        for v, i in zip(vals.tolist(), idx.tolist()):
            t = i + 1                                   # shift alignment
            tok_id = int(batch['input_ids'][0, t])
            result.append({
                'token': self.tokenizer.decode([tok_id]),
                'logprob': v,
            })
        return result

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

    def _print_samples(self, pairs: List[PreferencePair]) -> None:
        cfg = self.config
        if not cfg.print_samples or not pairs:
            return
        k = min(cfg.num_print_samples, len(pairs))
        for pair in pairs[:k]:
            print(f"\n[pair sample]")
            print(f"  chosen   : {self._decode_messages(pair.chosen)[:120]}")
            print(f"  rejected : {self._decode_messages(pair.rejected)[:120]}")

    def _decode_messages(self, messages: List[Message]) -> str:
        try:
            session = Session(self.tokenizer)
            for msg in messages:
                session.add_message(msg)
            return self.tokenizer.decode(
                session.input_ids, skip_special_tokens=True,
            )
        except Exception:
            return '<decode-error>'
