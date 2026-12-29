from typing import Any, Callable, Dict, Iterator, List, Optional
import torch
import torch.nn.functional as F
from codon.base import BasicModel
import os
from codon.config import field, configclass
from codon.pipeline.config import CompileMixin, CheckpointMixin, OptimizerMixin
from codon.pipeline.base import (
    BasicPipeline, move_to_device, resolve_compile_mode,
    slice_batch_value, split_chunk_slices, enable_auto_kda_compile,
    resolve_ce_chunk_size, resolve_gradient_checkpointing,
    resolve_prefetch_batches, resolve_fused_linear_ce,
)
from codon.pipeline.callback import Callback
from codon.pipeline.callbacks import AutoCheckpoint, ProgressBar
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput
from codon.block.engram import Engram
from codon.optim import (
    build_adamw, JointOptimizer, Muon, RowSparseAdam, ZeroRedundancyOptimizer,
)
from codon.loss.cross_entropy import chunked_cross_entropy, fused_linear_cross_entropy
from codon.utils.plan import ContextTrainingPlanner, StatefulPlanRunner, Stage, TrainingPlan

import math
import inspect

from tqdm import tqdm


# =========================================================================
# 1. Configuration (replaces build_config)
# =========================================================================

@configclass
class PretrainConfig(CompileMixin, CheckpointMixin, OptimizerMixin):
    # ---- model ----
    compiled: bool = field(default=True)
    # compile_step / compile_mode / gradient_checkpointing / ce_chunk_size /
    # fused_linear_ce / prefetch_batches come from CompileMixin.

    # ---- batch unpacking (for multimodal) ----
    # None = default text unpacking: batch -> ({'input_ids': inputs}, labels)
    # Custom signature: batch_builder(batch) -> (model_kwargs: dict, labels: Tensor)
    # e.g. a VLM: lambda b: ({'input_ids': b[1], 'images': b[3],
    #                      'image_patch_id': PATCH_ID}, b[2])
    batch_builder: Optional[Callable] = field(default=None)

    # ---- staged context plan ----
    # Progressive context (Foundation -> Expansion_* -> Stabilization) is off by default:
    # when off, train a single stage at target_context; set True for the old behaviour.
    progressive_context: bool = field(default=False)
    base_context: int = field(default=512)
    target_context: int = field(default=4096)
    global_batch_tokens: int = field(default=8192 * 2)
    step_mode: str = field(default='recommended')   # 'min' | 'recommended' | 'overfit'

    # ---- optimizer ----
    learning_rate: float = field(default=3e-4)
    weight_decay: float = field(default=0.1)
    beta1: float = field(default=0.9)
    beta2: float = field(default=0.95)
    eps: float = field(default=1e-8)
    grad_clip_norm: float = field(default=1.0)
    min_lr_ratio: float = field(default=0.1)
    warmup_steps: Optional[int] = field(default=None)
    # distributed_optimizer / optimizer_fused come from OptimizerMixin.
    # Gradient accumulation: split the batch into n micro-batches along dim 0, step after n backwards.
    # Splits one step's batch (global_batch_tokens) into N micro-batches, steps once after N backwards;
    # each micro-batch is scaled by its valid-token share, so gradients match one big batch (effective batch unchanged).
    grad_accum_steps: int = field(default=1)

    # ---- Engram parameter group (paper: Adam on tables, 5x LR, weight decay 0) ----
    # Detect Engram modules, move their tables into a separate RowSparseAdam;
    # tables skip global gradient clipping (sparse; clipping would crush their 1e-3 gradient norms).
    enable_engram_optimizer: bool = field(default=True)
    engram_lr_multiplier: float = field(default=5.0)
    engram_weight_decay: float = field(default=0.0)
    engram_clip_norm: Optional[float] = field(default=None)
    # Table optimizer LR schedule: 'cosine' shares warmup+cosine with the backbone;
    # 'constant' only warms up, then holds 5x the base LR (the paper usually does not decay tables).
    engram_lr_schedule: str = field(default='cosine')
    # Derive document_ids from EOS automatically and feed them to Engram (avoids N-grams
    # crossing documents in packed sequences); never overrides document_ids from a custom batch_builder.
    derive_engram_doc_ids: bool = field(default=True)
    # DDP/sharding: table gradients are already summed across ranks in backward, while DDP
    # averages dense gradients - to match semantics, multiply the summed table gradients by 1/world.
    # Set False if you hand-SUM all_reduce dense gradients instead of DDP averaging.
    ddp_table_grad_scaling: bool = field(default=True)

    # Sharded checkpoint: each rank writes only its own table shard (no full-table gather on rank0);
    # ranks must write to distinct paths/directories or they overwrite each other.
    sharded_checkpoint: bool = field(default=False)
    # Auto-shard checkpoints when tables exceed the threshold (each process writes its own shard,
    # avoiding a 5B+ parameter gather into rank0 CPU memory). With one process / unsharded tables
    # this only warns: the gather is unavoidable, so split by rank or shrink the tables.
    auto_shard_checkpoint: bool = field(default=True)
    auto_shard_threshold_bytes: int = field(default=2 * 1024 ** 3)
    # save_every_steps / keep_last / stream_shards come from CheckpointMixin.

    # ---- Muon (2D/4D backbone weights; embeddings/1D/norm stay on AdamW) ----
    use_muon: bool = field(default=False)
    muon_momentum: float = field(default=0.95)
    muon_lr_multiplier: float = field(default=1.0)
    muon_ns_steps: int = field(default=5)
    # Drive the backbone AdamW and Muon children through one JointOptimizer
    # (one optimizer object, one LR scheduler; requires use_muon=True).
    joint_optimizer: bool = field(default=False)

    # ---- checkpoints (internalised) ----
    ckpt_dir: str = field(default='./ckpt')

    # ---- progress bar ----
    use_progress: bool = field(default=True)

    # ---- sanity check (prefix prompt list) ----
    sanity_prompts: List[str] = field(default_factory=lambda: ['The'])
    sanity_every_steps: int = field(default=2000)
    sanity_max_new_tokens: int = field(default=50)


def cal_warmup(total_steps: int) -> int:
    if total_steps >= 20000:
        return max(2000, min(10000, int(total_steps * 0.05)))
    return max(1, int(total_steps * 0.08))


# =========================================================================
# 2. Hand-rolled LR scheduler (replaces the scheduler in build_optim_and_scheduler)
# =========================================================================

class WarmupCosineSchedule(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr_ratio=0.1, last_epoch=-1):
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps = max(1, int(total_steps))
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch + 1
        if step <= self.warmup_steps:
            scale = step / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(1.0, progress)
            cos = 0.5 * (1.0 + math.cos(math.pi * progress))
            scale = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cos
        return [base * scale for base in self.base_lrs]

    def load_state_dict(self, state_dict):
        '''Restore progress while keeping the current schedule horizon.

        The checkpoint stores the scheduler's ``total_steps`` / ``warmup_steps`` /
        ``min_lr_ratio`` as part of its state.  When a run is resumed with a
        different plan (for example switching ``step_mode`` from
        'recommended' to 'overfit'), those old values would otherwise replace
        the new plan's horizon and the LR would keep decaying toward the old
        total.  Progress (``last_epoch`` / ``_last_lr`` / ``base_lrs``) is still
        restored from the checkpoint.
        '''
        total_steps = self.total_steps
        warmup_steps = self.warmup_steps
        min_lr_ratio = self.min_lr_ratio
        super().load_state_dict(state_dict)
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio


# =========================================================================
# 3. Built-in callbacks: progress bar / auto checkpoint / sanity check
# =========================================================================

class _ProgressBar(ProgressBar):
    '''Pretraining progress bar: total scaled by the epoch budget, plus seq_len.'''

    def __init__(self, pipeline, num_epochs=1):
        super().__init__(pipeline, desc='Pretraining')
        self.num_epochs = num_epochs

    def _total(self, pipeline):
        return pipeline.total_steps * max(1, self.num_epochs)

    def _postfix(self, pipeline, metrics):
        return {'Seq': int(metrics.get('seq_len', 0))}


# Save policy is shared with SFT (last/final/interrupted/emergency + keep_last pruning).
_AutoCheckpoint = AutoCheckpoint


class _SanityCheck(Callback):
    '''Run run_sanity_check for each entry of sanity_prompts.'''

    def __init__(self, pipeline, prompts, every_steps, max_new_tokens, eos_id):
        self.pipeline = pipeline
        self.prompts = list(prompts) if prompts else ['The']
        self.every = every_steps
        self.max_new_tokens = max_new_tokens
        self.eos_id = eos_id

    def _run(self):
        from codon.kit.train import run_sanity_check
        for prompt in self.prompts:
            try:
                run_sanity_check(
                    self.pipeline.model,
                    self.pipeline._tokenizer,
                    self.pipeline.device,
                    self.eos_id,
                    self.pipeline.state.global_step,
                    prompt,
                )
            except Exception as e:
                tqdm.write(f'[!] Sanity check failed for prompt {prompt!r}: {e}')

    def on_train_start(self, pipeline):
        self._run()                               # run once at start (including after resume)

    def on_step_end(self, pipeline, metrics):
        if self.every and pipeline.state.global_step % self.every == 0:
            self._run()


# =========================================================================
# 4. The pipeline itself
# =========================================================================

class PretrainPipeline(BasicPipeline):
    def __init__(self, model, tokenizer, config, device=None, callbacks=None, seed=None):
        device = model.device if not device else device
        super().__init__(device, callbacks, seed)
        self.callbacks = list(self.callbacks)     # copy so the caller's list is not mutated

        self._model = model
        self._config = config
        raw_compile_mode = getattr(config, 'compile_mode', 'default')
        self._compile_mode = resolve_compile_mode(
            raw_compile_mode, model=self._model, device=self.device)
        self._model_compiled: Optional[CausalLanguageModel] = (
            torch.compile(self._model, dynamic=True,
                          mode=self._compile_mode)
            if config.compiled else None
        )
        self._tokenizer = tokenizer
        self._eos_id = tokenizer.fast_tokenizer.eos_token_id

        # ---- built lazily (filled by setup / iterate_epochs) ----
        self._plan = None
        self._total_steps = 0
        self._optimizers: Dict[str, torch.optim.Optimizer] = {}
        self._schedulers: Dict[str, torch.optim.lr_scheduler.LRScheduler] = {}
        self._optimizer = None    # alias of 'backbone' for legacy calls
        self._scheduler = None    # alias of 'backbone' for legacy calls
        self._engram_table_ids: set = set()
        self._ep_expert_ids: set = set()
        self._dataset = None
        self._runner = None
        self._step_fn = None
        self._accepts_doc_ids: Optional[bool] = None

        # Resolve auto training defaults once (explicit values win; None = auto).
        target_context = getattr(config, 'target_context', None) or None
        self._gradient_checkpointing = resolve_gradient_checkpointing(
            getattr(config, 'gradient_checkpointing', None),
            model=self._model, device=self.device, seq_len=target_context)
        self._ce_chunk_size = resolve_ce_chunk_size(
            getattr(config, 'ce_chunk_size', None),
            model=self._model, seq_len=target_context)
        self._fused_linear_ce = resolve_fused_linear_ce(
            getattr(config, 'fused_linear_ce', None),
            model=self._model, device=self.device)
        self._fused_ce_chunk_size = self._ce_chunk_size or 1024
        self._prefetch_batches = resolve_prefetch_batches(
            getattr(config, 'prefetch_batches', None), device=self.device)
        self._kda_auto_compile = {'compile_forward': 0, 'compile_train': 0}
        if (raw_compile_mode == 'auto' and not config.compiled
                and not getattr(config, 'compile_step', False)):
            # compile_mode='auto' without whole-model/step compilation: let KDA
            # layers opt into their own compiled forward/training path.
            self._kda_auto_compile = enable_auto_kda_compile(self._model)

        # ---- resume: base load_checkpoint runs before setup(), so buffer the payload ----
        self._pending_payload: Optional[Dict[str, Any]] = None
        self._pending_runner_state: Optional[Dict[str, Any]] = None

        # ---- inject built-in callbacks ----
        self._progress_cb = None
        self._ckpt_cb = None
        self._sanity_cb = None
        if config.use_progress:
            self._progress_cb = _ProgressBar(pipeline=self)
            self.callbacks.append(self._progress_cb)
        if config.save_every_steps:
            self._ckpt_cb = _AutoCheckpoint(
                pipeline=self, directory=config.ckpt_dir,
                every_steps=config.save_every_steps, keep_last=config.keep_last,
                stream_shards=getattr(config, 'stream_shards', False),
            )
            self.callbacks.append(self._ckpt_cb)
        if config.sanity_every_steps:
            self._sanity_cb = _SanityCheck(
                pipeline=self, prompts=config.sanity_prompts,
                every_steps=config.sanity_every_steps,
                max_new_tokens=config.sanity_max_new_tokens, eos_id=self._eos_id,
            )
            self.callbacks.append(self._sanity_cb)

    # ------------------------------------------------------------ properties
    @property
    def model(self) -> CausalLanguageModel:
        return self._model_compiled if self._model_compiled is not None else self._model

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @property
    def current_lr(self) -> float:
        scheduler = self._schedulers.get('backbone') or self._scheduler
        return scheduler.get_last_lr()[0] if scheduler is not None else 0.0

    def optimizers(self):
        if self._optimizers:
            return dict(self._optimizers)
        return {'main': self._optimizer} if self._optimizer is not None else {}

    def _engram_modules(self) -> List[tuple]:
        '''All Engram modules in the model as (name, module), sorted for determinism.'''
        return sorted(
            ((name, mod) for name, mod in self._model.named_modules()
             if isinstance(mod, Engram)),
            key=lambda item: item[0],
        )

    def _engram_table_bytes(self) -> int:
        '''Bytes the Engram tables need on disk (multiplied by world size to recover the full table).'''
        world = 1
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                world = dist.get_world_size()
        except ImportError:
            pass
        total = 0
        for _, module in self._engram_modules():
            tables = module.tables
            shard_factor = world if getattr(module, 'is_sharded', False) else 1
            total += tables.numel() * tables.element_size() * shard_factor
        return total

    def _sharded_checkpoint_enabled(self) -> bool:
        '''Whether to use the per-rank table-shard checkpoint path.

        Explicit ``sharded_checkpoint=True`` wins; otherwise ``auto_shard_checkpoint``
        applies when enabled and the table size reaches ``auto_shard_threshold_bytes``.
        '''
        if self._config.sharded_checkpoint:
            return True
        if not getattr(self._config, 'auto_shard_checkpoint', True):
            return False
        threshold = int(getattr(self._config, 'auto_shard_threshold_bytes', 0) or 0)
        if threshold <= 0:
            return False
        return self._engram_table_bytes() >= threshold

    def _distributed_rank_world(self):
        '''(rank, world_size) from the live process group, or launch env before setup().'''
        try:
            from codon.distributed import is_initialized
            if is_initialized():
                import torch.distributed as dist
                return dist.get_rank(), dist.get_world_size()
        except Exception:
            pass
        try:
            rank = int(os.environ.get('RANK', '0'))
            world = int(os.environ.get('WORLD_SIZE', '1'))
        except (TypeError, ValueError):
            return 0, 1
        return rank, max(world, 1)

    def _zero_checkpoint_sharded(self) -> bool:
        '''ZeRO-1 keeps only a rank-local optimizer shard, so every rank must
        write its own checkpoint file even when Engram tables are unsharded.'''
        if not getattr(self._config, 'distributed_optimizer', False):
            return False
        _, world = self._distributed_rank_world()
        return world > 1

    def _checkpoint_rank_sharded(self) -> bool:
        return self._sharded_checkpoint_enabled() or self._zero_checkpoint_sharded()

    def _rank_checkpoint_path(self, path: str) -> str:
        '''Append ``.rank{rank}.pt`` once when the checkpoint must be per-rank.'''
        if not self._checkpoint_rank_sharded():
            return path
        if self._has_rank_suffix(path):
            return path
        rank, _ = self._distributed_rank_world()
        return f'{path}.rank{rank}.pt'

    @staticmethod
    def _has_rank_suffix(path: str) -> bool:
        base = os.path.basename(path)
        if base.endswith('.pt') and '.rank' in base:
            suffix = base.rsplit('.rank', 1)[1][:-3]
            return suffix.isdigit()
        return False

    def _resolve_checkpoint_path(
        self, path: str, *, require_rank_file: Optional[bool] = None,
    ) -> str:
        '''Map a user-supplied checkpoint path to this rank's file.

        The per-rank naming decision (``_checkpoint_rank_sharded``) is independent of whether
        Engram tables are sharded: ZeRO-1 optimizer shards and Engram table shards each force
        one file per rank.  A path that already carries ``.rankN.pt`` is left untouched.
        '''
        if require_rank_file is None:
            require_rank_file = self._zero_checkpoint_sharded()
        if not self._checkpoint_rank_sharded() or self._has_rank_suffix(path):
            return path
        rank, _ = self._distributed_rank_world()
        candidate = f'{path}.rank{rank}.pt'
        if os.path.exists(candidate):
            return candidate
        if require_rank_file:
            raise FileNotFoundError(
                f'per-rank checkpoint for rank {rank} not found at {candidate}'
            )
        return path

    # ------------------------------------------------------------ setup
    def setup(self):
        from codon.distributed import is_initialized, init_from_env
        if not is_initialized():
            init_from_env()
        self._model = self._model.to(self.device)
        if self._gradient_checkpointing:
            self._model.set_checkpoint(True)

        self._plan = self._build_plan()
        self._total_steps = self._plan.total_steps
        self._plan.print_report()

        if (self._sharded_checkpoint_enabled() and self._engram_modules()
                and not any(module.is_sharded for _, module in self._engram_modules())):
            print('[*] Note: the tables in this process are not sharded (single process or world_size=1),'
                  'so a large-table checkpoint still gathers the full table into this process;'
                  'with multiple processes and sharded tables it saves per-rank shards automatically.')

        self._build_optimizer_and_scheduler()

        # resume payload: optimizer/scheduler are ready, so restore for real now
        if self._pending_payload is not None:
            self._apply_payload(self._pending_payload)
            self._pending_payload = None

        # process-level safety save (SIGTERM / kill / atexit after a crash)
        try:
            from codon.utils.lifecycle import exit_manager
            exit_manager.register(self._exit_safety_save)
        except Exception:
            pass

        # calling setup() then train() must not re-initialise (rebuild optimizers / re-register safety save)
        self._setup_done = True

    def _build_plan(self) -> TrainingPlan:
        '''Build the training plan.

        With ``progressive_context=False`` (default) the three-stage plan collapses into
        a single stage at target_context; ``True`` enables Foundation ->
        Expansion_* -> Stabilization progressive context.
        '''
        cfg = self._config
        planner = ContextTrainingPlanner(
            self._model,
            step_mode=cfg.step_mode,
            base_context=cfg.base_context,
            target_context=cfg.target_context,
            global_batch_tokens=cfg.global_batch_tokens,
        )
        staged = planner.generate_plan()
        if cfg.progressive_context or len(staged.stages) <= 1:
            return staged

        # Fixed context: keep the planner's total_tokens budget; recompute batch/chunk from
        # target_context (seq_len+1 is the ChunkedTokenStream span).
        seq_len = cfg.target_context
        effective_len = seq_len + 1
        # Round to the nearest number of sequences: flooring wastes almost a
        # whole sequence per step whenever the budget is just below a multiple
        # of (seq_len + 1), e.g. 16384 // 2049 == 7 instead of 8.
        batch_size = max(1, int(round(cfg.global_batch_tokens / effective_len)))
        chunk_len = batch_size * effective_len
        steps = math.ceil(staged.total_tokens / chunk_len)
        stage = Stage(
            name='Fixed',
            seq_len=seq_len,
            chunk_len=chunk_len,
            batch_size=batch_size,
            tokens=staged.total_tokens,
            steps=steps,
        )
        return TrainingPlan(
            total_tokens=staged.total_tokens,
            total_steps=steps,
            stages=[stage],
            step_mode=staged.step_mode,
        )

    def _build_optimizer_and_scheduler(self):
        cfg = self._config
        warmup = cfg.warmup_steps if cfg.warmup_steps is not None else cal_warmup(self._total_steps)
        use_joint = bool(getattr(cfg, 'joint_optimizer', False))
        if use_joint and not cfg.use_muon:
            raise ValueError(
                'joint_optimizer=True requires use_muon=True (the joint optimizer '
                'combines the Muon and AdamW children)')

        engrams = self._engram_modules()
        table_ids = {id(mod.tables) for _, mod in engrams}
        self._engram_table_ids = table_ids
        # Expert-parallel routed experts hold a different slice of experts on
        # every rank.  They must stay outside the replicated-parameter ZeRO
        # sharding; their gradients already come from all ranks via the EP
        # all-to-all and are averaged (divided by world size) in train_step.
        ep_expert_ids = set()
        for module in self._model.modules():
            if getattr(module, 'ep_size', 1) > 1 and hasattr(module, 'parallel_experts'):
                ep_expert_ids.update(id(p) for p in module.parallel_experts.parameters())
        self._ep_expert_ids = ep_expert_ids

        dense_named: List[tuple] = []
        table_params: List[torch.Tensor] = []
        ep_expert_params: List[torch.Tensor] = []
        for name, param in self._model.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in table_ids:
                table_params.append(param)
            elif id(param) in ep_expert_ids:
                ep_expert_params.append(param)
            else:
                dense_named.append((name, param))

        muon_params: List[torch.Tensor] = []
        decay, no_decay = [], []
        for name, param in dense_named:
            low = name.lower()
            if cfg.use_muon:
                is_embedding = 'emb' in low or low.endswith('proj_out.weight')
                if param.ndim in (2, 4) and not is_embedding:
                    muon_params.append(param)
                    continue
            if param.ndim <= 1 or 'norm' in low:
                no_decay.append(param)
            else:
                decay.append(param)

        optimizers: Dict[str, torch.optim.Optimizer] = {}
        adamw_backbone = build_adamw(
            [
                {'params': decay, 'weight_decay': cfg.weight_decay},
                {'params': no_decay, 'weight_decay': 0.0},
            ],
            lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
            fused=getattr(cfg, 'optimizer_fused', None),
        )
        muon_opt = None
        if muon_params:
            muon_opt = Muon(
                muon_params,
                lr=cfg.learning_rate * cfg.muon_lr_multiplier,
                momentum=cfg.muon_momentum,
                ns_steps=cfg.muon_ns_steps,
            )
        if use_joint and muon_opt is not None:
            optimizers['backbone'] = JointOptimizer({
                'adamw': adamw_backbone,
                'muon': muon_opt,
            })
        else:
            optimizers['backbone'] = adamw_backbone
            if muon_opt is not None:
                optimizers['muon'] = muon_opt
        if ep_expert_params:
            optimizers['ep_experts'] = build_adamw(
                [{'params': ep_expert_params, 'weight_decay': cfg.weight_decay}],
                lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
                fused=getattr(cfg, 'optimizer_fused', None),
            )
        if table_params and cfg.enable_engram_optimizer:
            # RowSparseAdam needs sparse COO gradients; mutate the module config so callers need not
            # remember to pass sparse_grad=True to every Engram.
            for _, module in engrams:
                module.config.sparse_grad = True
            # RowSparseAdam updates only hit rows, avoiding dense gradients/Adam state for 5.7B-parameter tables.
            optimizers['engram_tables'] = RowSparseAdam(
                table_params,
                lr=cfg.learning_rate * cfg.engram_lr_multiplier,
                betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
                weight_decay=cfg.engram_weight_decay,
            )

        self._zero_manages_clipping = False
        if getattr(cfg, 'distributed_optimizer', False):
            from codon.distributed import is_initialized
            if not is_initialized():
                raise RuntimeError(
                    'distributed_optimizer=True requires torch.distributed to be '
                    'initialized (e.g. torchrun or codon.distributed.init_from_env())'
                )
            clip = cfg.grad_clip_norm if cfg.grad_clip_norm and cfg.grad_clip_norm > 0 else None
            joint_backbone = optimizers['backbone']
            if isinstance(joint_backbone, JointOptimizer):
                # Each update rule needs its own sharding granularity: AdamW
                # shards per element, Muon per whole parameter.  Wrap the
                # children individually, then keep them under the joint facade.
                shared = joint_backbone.child_optimizers
                joint_backbone.replace_children({
                    name: ZeroRedundancyOptimizer(
                        child,
                        shard_mode='param' if name == 'muon' else 'element',
                        average=True,
                        grad_clip_norm=clip,
                    )
                    for name, child in shared.items()
                })
            else:
                optimizers['backbone'] = ZeroRedundancyOptimizer(
                    joint_backbone,
                    shard_mode='element',
                    average=True,
                    grad_clip_norm=clip,
                )
                if 'muon' in optimizers:
                    optimizers['muon'] = ZeroRedundancyOptimizer(
                        optimizers['muon'],
                        shard_mode='param',
                        average=True,
                        grad_clip_norm=clip,
                    )
            self._zero_manages_clipping = True

        self._optimizers = optimizers
        schedule = getattr(cfg, 'engram_lr_schedule', 'cosine')
        if schedule not in ('cosine', 'constant'):
            raise ValueError(
                f"engram_lr_schedule must be 'cosine' or 'constant', got {schedule!r}")
        self._schedulers = {}
        for name, opt in optimizers.items():
            if name == 'engram_tables' and schedule == 'constant':
                # Linear warmup only, then hold 5x the base LR (no decay).
                self._schedulers[name] = torch.optim.lr_scheduler.LambdaLR(
                    opt,
                    lr_lambda=lambda step: min(
                        1.0, (step + 1) / max(1, warmup)),
                )
            else:
                self._schedulers[name] = WarmupCosineSchedule(
                    opt, warmup_steps=warmup,
                    total_steps=self._total_steps, min_lr_ratio=cfg.min_lr_ratio,
                )
        # Legacy compatibility: _optimizer/_scheduler point at the backbone.
        self._optimizer = optimizers['backbone']
        self._scheduler = self._schedulers['backbone']

    # ------------------------------------------------------------ data / epochs
    def _ensure_runner(self, dataset):
        if self._runner is not None and self._dataset is dataset:
            return
        self._dataset = dataset
        from codon.distributed import rank_world
        rank, world = rank_world()
        self._runner = StatefulPlanRunner(
            self._plan, dataset, self._eos_id, rank=rank, world_size=world)
        if self._pending_runner_state is not None:
            self._runner.load_state_dict(self._pending_runner_state)
            self._pending_runner_state = None

    def iterate_epochs(self, dataset):
        '''One "epoch" == one full pass over the plan (single Fixed stage by default; Foundation -> Expansion_* -> Stabilization with progressive_context=True).'''
        self._ensure_runner(dataset)
        from codon.distributed import rank_world
        while True:
            yield self._runner
            rank, world = rank_world()
            self._runner = StatefulPlanRunner(
                self._plan, self._dataset, self._eos_id, rank=rank, world_size=world)

    # ------------------------------------------------------------ one training step
    @staticmethod
    def _default_batch_builder(batch):
        '''Default unpacking: ``(stage, inputs, labels)`` -> ``({'input_ids': inputs}, labels)``.'''
        if len(batch) == 3:
            _, inputs, labels = batch
        else:
            inputs, labels = batch
        return {'input_ids': inputs}, labels

    def _unpack_batch(self, batch):
        '''Unpack one batch into ``(model kwargs, labels)`` via ``batch_builder``.

        The default handles text ``(stage, inputs, labels)``; multimodal (images + placeholder indices)
        only needs a custom ``batch_builder``, not a different training loop.
        '''
        builder = getattr(self._config, 'batch_builder', None)
        if builder is None:
            return self._default_batch_builder(batch)
        return builder(batch)

    @staticmethod
    def _to_device(value, device, non_blocking: bool = False):
        '''Recursively move tensors in the kwargs to the device (see ``codon.pipeline.base.move_to_device``).

        Multimodal ``images`` may be a flat image list or one sub-list per batch row; flattening
        would lose batch ownership, so containers are rebuilt level by level instead of flattened.
        '''
        return move_to_device(value, device, non_blocking=non_blocking)

    def _fwd_loss_bwd(self, model_kwargs, labels, loss_scale: float = 1.0):
        '''Forward + CE/aux loss + backward; the whole function is compiled when ``compile_step`` is on.

        ``loss_scale`` serves gradient accumulation: a micro-batch CE is the mean over its tokens, and summing
        would amplify gradients N times (N = micro-batch count). Scaling by ``micro-batch valid tokens / batch valid tokens``
        before backward matches the all-token mean of one big batch exactly.
        The returned loss stays unscaled so logging can weight by token count.
        '''
        with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype()):
            ce_chunk = int(getattr(self, '_ce_chunk_size', 0) or 0)
            if getattr(self, '_fused_linear_ce', False):
                output: CausalLanguageModelOutput = self.model(
                    **model_kwargs, return_last_hidden=True)
                if output.last_hidden_state is None:
                    raise RuntimeError(
                        'fused_linear_ce is enabled but the model returned no last_hidden_state')
                proj = self._model.proj_out
                loss = fused_linear_cross_entropy(
                    output.last_hidden_state, proj.weight, labels,
                    getattr(proj, 'bias', None), ignore_index=-100,
                    chunk_size=getattr(self, '_fused_ce_chunk_size', 1024))
            else:
                output = self.model(**model_kwargs)
                if ce_chunk > 0:
                    loss = chunked_cross_entropy(
                        output.logits, labels, ignore_index=-100, chunk_size=ce_chunk)
                else:
                    loss = F.cross_entropy(
                        output.logits.view(-1, output.logits.size(-1)), labels.view(-1))
            if output.aux_loss is not None:
                loss = loss + output.aux_loss
        (loss * loss_scale).backward()
        return loss

    def _get_step_fn(self):
        '''Lazily built (compiled on the first ``train_step`` so setup does not wait).'''
        if getattr(self, '_step_fn', None) is None:
            if getattr(self._config, 'compile_step', False):
                mode = self._compile_mode
                self._step_fn = torch.compile(
                    self._fwd_loss_bwd, dynamic=False, mode=mode)
            else:
                self._step_fn = self._fwd_loss_bwd
        return self._step_fn

    def _model_accepts_document_ids(self) -> bool:
        '''Whether model.forward accepts ``document_ids`` (Engram document boundaries).'''
        if self._accepts_doc_ids is None:
            try:
                params = inspect.signature(self._model.forward).parameters
            except (TypeError, ValueError):
                params = {}
            self._accepts_doc_ids = 'document_ids' in params
        return self._accepts_doc_ids

    @staticmethod
    def _derive_document_ids(input_ids, eos_id):
        '''Derive document segment ids from EOS positions.

        EOS belongs to the previous segment; the first token after EOS opens a new one, so segment starts
        reset Engram's N-gram window and never look up across documents.
        '''
        is_eos = (input_ids == eos_id).to(torch.int64)
        return is_eos.cumsum(dim=-1) - is_eos

    def _add_document_ids(self, model_kwargs):
        '''Add ``document_ids`` for models with Engram (only when forward accepts it).'''
        if not getattr(self._config, 'derive_engram_doc_ids', True):
            return model_kwargs
        if 'document_ids' in model_kwargs:
            return model_kwargs
        input_ids = model_kwargs.get('input_ids')
        if input_ids is None or self._eos_id is None:
            return model_kwargs
        if not self._engram_modules() or not self._model_accepts_document_ids():
            return model_kwargs
        out = dict(model_kwargs)
        out['document_ids'] = self._derive_document_ids(input_ids, self._eos_id)
        return out

    def train_step(self, batch):
        model_kwargs, labels = self._unpack_batch(batch)
        model_kwargs = self._add_document_ids(model_kwargs)
        non_blocking = self.device.type == 'cuda'
        model_kwargs = {
            k: self._to_device(v, self.device, non_blocking=non_blocking)
            for k, v in model_kwargs.items()
        }
        labels = labels.to(self.device, non_blocking=non_blocking)

        for optimizer in self._optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        # ---- gradient accumulation: micro-batches along dim 0, one step after n backwards ----
        # scale each micro-batch loss by valid tokens of the micro-batch / of the batch before backward
        # so gradients match one big batch (otherwise they are amplified N times).
        accum = max(1, int(getattr(self._config, 'grad_accum_steps', 1) or 1))
        batch_size = labels.shape[0]
        # Keep the token statistics on-device and sync to Python only once at the
        # end: the old code called .item()/float() per micro-batch, stalling the
        # GPU between every forward/backward in gradient accumulation.
        valid_mask = (labels != -100)
        total_valid = valid_mask.sum()
        total_loss = labels.new_zeros((), dtype=torch.float32)
        total_tokens = labels.new_zeros((), dtype=torch.float32)
        ones = torch.ones((), dtype=torch.float32, device=labels.device)
        for chunk in split_chunk_slices(batch_size, accum):
            chunk_kwargs = {k: slice_batch_value(v, chunk, batch_size)
                            for k, v in model_kwargs.items()}
            chunk_labels = labels[chunk]
            n_tok = valid_mask[chunk].sum().float()
            scale = torch.where(
                total_valid > 0, n_tok / total_valid.clamp(min=1).float(), ones,
            )
            loss = self._get_step_fn()(chunk_kwargs, chunk_labels, scale)
            total_loss = total_loss + loss.detach().float() * n_tok
            total_tokens += n_tok

        self._scale_sharded_table_grads()
        self._scale_ep_expert_grads()

        if (self._config.grad_clip_norm and self._config.grad_clip_norm > 0
                and not getattr(self, '_zero_manages_clipping', False)):
            dense = [p for p in self._model.parameters()
                     if p.requires_grad and id(p) not in self._engram_table_ids]
            if dense:
                torch.nn.utils.clip_grad_norm_(dense, self._config.grad_clip_norm)
        if (self._config.grad_clip_norm and self._config.grad_clip_norm > 0
                and getattr(self, '_zero_manages_clipping', False)
                and getattr(self, '_ep_expert_ids', None)):
            ep_params = [p for p in self._model.parameters()
                         if p.requires_grad and id(p) in self._ep_expert_ids]
            if ep_params:
                torch.nn.utils.clip_grad_norm_(ep_params, self._config.grad_clip_norm)
        if (self._config.engram_clip_norm
                and self._config.engram_clip_norm > 0):
            self._clip_table_grads(self._config.engram_clip_norm)

        for optimizer in self._optimizers.values():
            optimizer.step()
        for scheduler in self._schedulers.values():
            scheduler.step()

        return {
            # Deferred host sync: keep the scalar on-device; MetricsTracker,
            # the progress bar and checkpoints materialise it lazily.
            'loss/train': total_loss / total_tokens.clamp(min=1),
            'lr': self.current_lr,
            # take seq_len from the plan when batch[0] is a stage; custom batch_builders may omit it
            'seq_len': float(getattr(batch[0], 'seq_len', labels.shape[-1])),
        }

    def _scale_sharded_table_grads(self):
        '''Match sharded table gradients to DDP's dense-gradient averaging semantics.'''
        if not self._config.ddp_table_grad_scaling:
            return
        try:
            import torch.distributed as dist
        except ImportError:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size() <= 1:
            return
        for _, module in self._engram_modules():
            if module.is_sharded:
                module.prepare_sharded_grads_for_ddp()

    def _clip_table_grads(self, max_norm: float):
        '''Optional: clip table gradients separately (off by default, enabled explicitly).

        Sparse COO gradients cannot go through ``clip_grad_norm_``, so scale by the ``_values()``
        norm; dense table gradients take the standard path.
        '''
        for _, module in self._engram_modules():
            grad = module.tables.grad
            if grad is None:
                continue
            if grad.is_sparse:
                values = grad._values()
                norm = values.norm()
                if norm > max_norm:
                    values.mul_(max_norm / (norm + 1e-12))
            else:
                torch.nn.utils.clip_grad_norm_([module.tables], max_norm)

    def _scale_ep_expert_grads(self):
        '''Divide expert-parallel expert gradients by world size.

        The EP all-to-all backward accumulates token gradients from every rank
        onto the owning rank.  With distributed-optimizer averaging of the
        replicated (dense/gate/shared) parameters, the effective objective is
        the mean of per-rank losses, so the accumulated expert gradients need
        the same 1/world_size factor.
        '''
        if not getattr(self._config, 'distributed_optimizer', False):
            return
        ids = getattr(self, '_ep_expert_ids', None)
        if not ids:
            return
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()):
            return
        world = dist.get_world_size()
        if world <= 1:
            return
        inv = 1.0 / world
        for p in self._model.parameters():
            if id(p) in ids and p.grad is not None:
                p.grad.mul_(inv)

    # ------------------------------------------------------------ resume conversion
    @staticmethod
    def _plan_stage_fields(stage):
        '''Return (seq_len, chunk_len, steps) for a new or serialized stage.'''
        if isinstance(stage, dict):
            return (
                int(stage.get('seq_len', 0)),
                int(stage.get('chunk_len', 0)),
                int(stage.get('steps', 0)),
            )
        return (
            int(getattr(stage, 'seq_len', 0)),
            int(getattr(stage, 'chunk_len', 0)),
            int(getattr(stage, 'steps', 0)),
        )

    def _plan_metadata(self, plan=None):
        '''Serializable description of the current plan, stored in checkpoints.'''
        plan = self._plan if plan is None else plan
        if plan is None:
            return None
        stages = []
        for stage in plan.stages:
            seq_len, chunk_len, steps = self._plan_stage_fields(stage)
            stages.append({
                'name': str(getattr(stage, 'name', '')),
                'seq_len': seq_len,
                'batch_size': int(getattr(stage, 'batch_size', 0)),
                'chunk_len': chunk_len,
                'tokens': int(getattr(stage, 'tokens', 0)),
                'steps': steps,
            })
        return {
            'step_mode': getattr(plan, 'step_mode', None),
            'total_tokens': int(getattr(plan, 'total_tokens', 0)),
            'total_steps': int(getattr(plan, 'total_steps', 0)),
            'global_batch_tokens': int(getattr(self._config, 'global_batch_tokens', 0)),
            'stages': stages,
        }

    def _plan_signature(self, plan):
        if not isinstance(plan, dict):
            return None
        stages = plan.get('stages') or []
        return (
            int(plan.get('total_tokens', 0) or 0),
            int(plan.get('total_steps', 0) or 0),
            tuple(self._plan_stage_fields(stage) for stage in stages),
        )

    @classmethod
    def _tokens_for_step(cls, step, stages):
        '''Token progress after ``step`` completed training steps of a plan.'''
        step = max(0, int(step))
        tokens = 0
        for stage in stages:
            _, chunk_len, stage_steps = cls._plan_stage_fields(stage)
            take = min(step, max(0, stage_steps))
            tokens += take * chunk_len
            step -= take
            if step <= 0:
                return tokens
        if stages and step > 0:
            tokens += step * cls._plan_stage_fields(stages[-1])[1]
        return tokens

    @classmethod
    def _locate_step_by_tokens(cls, tokens, stages):
        '''Map token progress to (plan_step, stage_index, step_within_stage).'''
        tokens = max(0, int(tokens))
        done_steps = 0
        for index, stage in enumerate(stages):
            _, chunk_len, stage_steps = cls._plan_stage_fields(stage)
            capacity = chunk_len * max(0, stage_steps)
            if tokens < capacity:
                within = tokens // max(1, chunk_len)
                return done_steps + within, index, within
            tokens -= capacity
            done_steps += stage_steps
        return done_steps, len(stages), 0

    def _convert_step(self, step, old_stages, new_stages):
        '''Preserve token progress when the step size / plan stages change.'''
        old_steps = sum(self._plan_stage_fields(s)[2] for s in old_stages)
        new_steps = sum(self._plan_stage_fields(s)[2] for s in new_stages)
        if old_steps <= 0 or new_steps <= 0:
            return int(step), 0, 0
        old_plan_tokens = sum(
            self._plan_stage_fields(s)[1] * self._plan_stage_fields(s)[2]
            for s in old_stages
        )
        new_plan_tokens = sum(
            self._plan_stage_fields(s)[1] * self._plan_stage_fields(s)[2]
            for s in new_stages
        )
        if old_plan_tokens <= 0 or new_plan_tokens <= 0:
            return int(step), 0, 0
        step = max(0, int(step))
        old_cycles, within = divmod(step, old_steps)
        tokens = old_cycles * old_plan_tokens + self._tokens_for_step(within, old_stages)
        new_cycles, remaining_tokens = divmod(tokens, new_plan_tokens)
        remaining_step, stage_index, step_within = self._locate_step_by_tokens(
            remaining_tokens, new_stages)
        return new_cycles * new_steps + remaining_step, stage_index, step_within

    @staticmethod
    def _checkpoint_total_steps(payload):
        '''Best-effort old scheduler horizon for checkpoints written before plan metadata.'''
        schedulers = payload.get('schedulers')
        if isinstance(schedulers, dict):
            for state in schedulers.values():
                if isinstance(state, dict) and state.get('total_steps') is not None:
                    try:
                        return int(state['total_steps'])
                    except (TypeError, ValueError):
                        continue
        scheduler = payload.get('scheduler')
        if isinstance(scheduler, dict) and scheduler.get('total_steps') is not None:
            try:
                return int(scheduler['total_steps'])
            except (TypeError, ValueError):
                pass
        return None

    def _infer_legacy_tokens_per_step(self, old_total_steps, new_plan):
        '''Recover the old chunk length from the budget family and old step count.

        The planner computes ``steps = ceil(tokens_per_step_mode / chunk_len)``.
        For a legacy checkpoint only the old ``total_steps`` is stored; trying the
        token budgets produced by the same planner recovers the unique chunk length
        that could have produced it (returns None when ambiguous).
        '''
        if self._plan is None or not self._plan.stages:
            return None
        if old_total_steps <= 1:
            return None
        model = self._model
        if isinstance(model, BasicModel):
            param_count = model.count_params(active_only=True)
        else:
            param_count = sum(p.numel() for p in model.parameters())
        seq_len = int(new_plan['stages'][0]['seq_len'])
        effective_len = seq_len + 1
        budgets = [int(self._plan.total_tokens)]
        budgets.extend(int(param_count * tpp) for tpp in (80.0, 200.0, 20.0))
        candidates = set()
        seen_budgets = set()
        for budget in budgets:
            if budget <= 0 or budget in seen_budgets:
                continue
            seen_budgets.add(budget)
            # ceil(budget / chunk) == old_total_steps
            low = math.ceil(budget / old_total_steps)
            high = (budget - 1) // (old_total_steps - 1)
            if low > high:
                continue
            k_min = max(1, math.ceil(low / effective_len))
            k_max = high // effective_len
            for k in range(k_min, k_max + 1):
                candidates.add(k * effective_len)
        if len(candidates) == 1:
            return next(iter(candidates))
        return None

    def _resume_conversion(self, payload):
        '''Return conversion context when a checkpoint is resumed with a different plan.'''
        if self._plan is None or not isinstance(payload, dict):
            return None
        new_plan = self._plan_metadata()
        old_plan = payload.get('plan')
        if isinstance(old_plan, dict) and old_plan.get('stages'):
            old_stages = list(old_plan['stages'])
            if self._plan_signature(old_plan) == self._plan_signature(new_plan):
                return None
        else:
            old_total_steps = self._checkpoint_total_steps(payload)
            if old_total_steps is None or old_total_steps == int(new_plan['total_steps']):
                return None
            old_chunk_len = self._infer_legacy_tokens_per_step(
                old_total_steps, new_plan)
            if old_chunk_len is None:
                raise ValueError(
                    'Cannot resume a checkpoint with a different training plan: '
                    f'old total_steps={old_total_steps:,}, new total_steps='
                    f'{new_plan["total_steps"]:,}, and the old tokens per step could '
                    'not be inferred. Resume once with the original --batch-tokens, '
                    'or start a new checkpoint.')
            seq_len = int(new_plan['stages'][0]['seq_len'])
            old_stages = [{
                'name': 'legacy',
                'seq_len': seq_len,
                'chunk_len': old_chunk_len,
                'steps': old_total_steps,
            }]
            print(f'[*] Legacy checkpoint without plan metadata: inferred old '
                  f'tokens/step = {old_chunk_len:,} from {old_total_steps:,} steps.')
        old_step = int(self.state.global_step)
        new_step, new_stage_idx, new_within = self._convert_step(
            old_step, old_stages, new_plan['stages'])
        old_plan_steps = sum(self._plan_stage_fields(s)[2] for s in old_stages)
        new_plan_steps = sum(self._plan_stage_fields(s)[2]
                             for s in new_plan['stages'])
        new_epoch = 0
        if old_plan_steps > 0 and new_plan_steps > 0:
            old_cycles, within = divmod(max(0, old_step), old_plan_steps)
            old_plan_tokens = sum(
                self._plan_stage_fields(s)[1] * self._plan_stage_fields(s)[2]
                for s in old_stages
            )
            new_plan_tokens = sum(
                self._plan_stage_fields(s)[1] * self._plan_stage_fields(s)[2]
                for s in new_plan['stages']
            )
            if old_plan_tokens > 0 and new_plan_tokens > 0:
                tokens = (old_cycles * old_plan_tokens
                          + self._tokens_for_step(within, old_stages))
                new_epoch = tokens // new_plan_tokens
        return {
            'old_stages': old_stages,
            'new_stages': new_plan['stages'],
            'old_step': old_step,
            'new_step': new_step,
            'new_epoch': new_epoch,
            'new_stage_idx': new_stage_idx,
            'new_within': new_within,
        }

    @staticmethod
    def _sync_scheduler_lr(sched):
        '''Write the scheduler's LR at its restored progress back to the optimizer.'''
        if sched is None or not hasattr(sched, 'get_lr'):
            return
        try:
            lrs = list(sched.get_lr())
        except Exception:
            return
        sched._last_lr = lrs
        optimizer = getattr(sched, 'optimizer', None)
        if optimizer is not None:
            for group, lr in zip(optimizer.param_groups, lrs):
                group['lr'] = lr

    def _convert_scheduler_state(self, state, conversion):
        if conversion is None or not isinstance(state, dict):
            return state
        last_epoch = state.get('last_epoch')
        if last_epoch is None:
            return state
        new_last, _, _ = self._convert_step(
            int(last_epoch), conversion['old_stages'], conversion['new_stages'])
        if new_last == int(last_epoch):
            return state
        state = dict(state)
        state['last_epoch'] = new_last
        if '_step_count' in state:
            state['_step_count'] = new_last + 1
        return state

    def _convert_runner_state(self, runner_state, conversion):
        if not isinstance(runner_state, dict):
            return runner_state
        old_stages = conversion['old_stages']
        old_step = int(conversion['old_step'])
        old_stage_idx = int(runner_state.get('current_stage_idx', 0) or 0)
        old_within = int(runner_state.get('step_within_stage', 0) or 0)
        old_steps = sum(self._plan_stage_fields(s)[2] for s in old_stages)
        runner_plan_step = None
        if 0 <= old_stage_idx <= len(old_stages):
            done = sum(self._plan_stage_fields(s)[2]
                       for s in old_stages[:old_stage_idx])
            runner_plan_step = done + old_within
        # The batch prefetcher may have consumed a few batches ahead of the last
        # optimizer step; allow that window, but reject a stale stream (e.g. an
        # aborted launch saved after resetting the runner).
        expected = old_step % old_steps if old_steps > 0 else 0
        prefetch = max(0, int(getattr(self, '_prefetch_batches', 0) or 0))
        consistent = (
            old_steps > 0 and runner_plan_step is not None
            and expected <= runner_plan_step <= expected + prefetch
        )
        out = dict(runner_state)
        out['current_stage_idx'] = int(conversion['new_stage_idx'])
        out['step_within_stage'] = int(conversion['new_within'])
        if conversion['new_stage_idx'] >= len(conversion['new_stages']):
            out.pop('stream_state', None)
        elif not consistent:
            out.pop('stream_state', None)
        return out

    # ------------------------------------------------------------ checkpoint
    def state_payload(self):
        modules = self._engram_modules()
        sharded = self._sharded_checkpoint_enabled() and any(
            module.is_sharded for _, module in modules
        )
        if sharded:
            # each rank serialises only its own table shard, no rank0 gather.
            engram_meta = []
            engram_shards = [
                {'name': name, 'shard': module.checkpoint_shard()}
                for name, module in modules
            ]
        else:
            engram_meta = [
                {'name': name, 'meta': module.checkpoint_meta()}
                for name, module in modules
            ]
            engram_shards = None
        payload = {
            'model': self._model.state_dict(),
            'optimizers': {
                name: opt.state_dict() for name, opt in self._optimizers.items()
            },
            'schedulers': {
                name: sched.state_dict() for name, sched in self._schedulers.items()
            },
            # tables are stored separately: rank0 holds the full table by default; with sharded_checkpoint
            # each rank stores its own engram_shards instead.
            'engram': engram_meta,
            'runner': self._runner.state_dict() if self._runner is not None else None,
            'plan': self._plan_metadata(),
        }
        if engram_shards is not None:
            payload['engram_shards'] = engram_shards
            payload['engram_world_size'] = (
                modules[0][1].world_size if modules else 1
            )
        return payload

    def load_state_payload(self, payload):
        '''base.load_checkpoint() runs before setup(), so buffer here and restore after setup.'''
        self._pending_payload = payload
        if self._setup_done:
            self._apply_payload(payload)

    def _apply_payload(self, payload):
        conversion = self._resume_conversion(payload)
        if conversion is not None:
            old_chunk = self._plan_stage_fields(conversion['old_stages'][0])[1]
            new_chunk = self._plan_stage_fields(conversion['new_stages'][0])[1]
            print(f'[*] Resuming with a changed plan: tokens/step {old_chunk:,} -> '
                  f'{new_chunk:,}; global_step {conversion["old_step"]:,} -> '
                  f'{conversion["new_step"]:,}; stage {conversion["new_stage_idx"]}, '
                  f'step within stage {conversion["new_within"]:,}.')
            self.state.global_step = int(conversion['new_step'])
            self.state.epoch = int(conversion['new_epoch'])
        engram_metas = {
            item.get('name'): item.get('meta')
            for item in (payload.get('engram') or [])
        }
        engram_shards = {
            item.get('name'): item.get('shard')
            for item in (payload.get('engram_shards') or [])
        }
        if payload.get('model') is not None:
            state = payload['model']
            table_names = set(engram_metas) | set(engram_shards)
            if table_names:
                # table shapes vary with sharding (world_size), so they cannot go through load_state_dict;
                # other parameters load normally; tables are restored later from engram metadata/shard.
                prefixes = tuple(f'{name}.tables' for name in table_names)
                state = {
                    key: value for key, value in state.items()
                    if not key.startswith(prefixes)
                }
            self._model.load_state_dict(state, strict=False)
        for optimizer in self._optimizers.values():
            if hasattr(optimizer, 'sync_from_params'):
                optimizer.sync_from_params()
        # Restore tables independently of model state: old/trimmed checkpoints may lack model state
        # while still carrying engram tables, so do not skip them.
        if engram_metas or engram_shards:
            self._restore_engram_tables(engram_metas, engram_shards)

        optimizers = payload.get('optimizers')
        legacy_joint = False
        if optimizers is not None:
            backbone_opt = self._optimizers.get('backbone')
            backbone_state = optimizers.get('backbone')
            legacy_joint = (
                isinstance(backbone_opt, JointOptimizer)
                and isinstance(backbone_state, dict)
                and '__joint_optimizer__' not in backbone_state
                and 'muon' in optimizers
            )
            if legacy_joint:
                # Checkpoint written with separate backbone (AdamW) + muon
                # optimizers; restore each into the matching joint child.
                backbone_opt.load_legacy_state_dict(
                    backbone_state, optimizers['muon'])
            for name, state in optimizers.items():
                if legacy_joint and name in ('backbone', 'muon'):
                    continue
                if name in self._optimizers:
                    self._optimizers[name].load_state_dict(state)
        elif payload.get('optimizer') is not None and self._optimizer is not None:
            # legacy checkpoint (single optimizer).
            self._optimizer.load_state_dict(payload['optimizer'])

        schedulers = payload.get('schedulers')
        if schedulers is not None:
            for name, state in schedulers.items():
                if name not in self._schedulers:
                    continue
                state = self._convert_scheduler_state(state, conversion)
                if legacy_joint and name == 'backbone':
                    # Keep the joint scheduler's base_lrs (they encode the
                    # Muon LR multiplier / group layout); restore progression.
                    sched = self._schedulers[name]
                    if isinstance(state, dict) and 'last_epoch' in state:
                        sched.last_epoch = int(state['last_epoch'])
                    if conversion is not None:
                        self._sync_scheduler_lr(sched)
                    continue
                sched = self._schedulers[name]
                legacy_base_lrs = state.get('base_lrs') if isinstance(state, dict) else None
                if (legacy_base_lrs is not None
                        and len(legacy_base_lrs) != len(sched.base_lrs)):
                    raise ValueError(
                        f'Cannot restore scheduler {name!r}: checkpoint has '
                        f'{len(legacy_base_lrs)} parameter groups, current scheduler '
                        f'has {len(sched.base_lrs)} (e.g. checkpoint was written '
                        f'without/with a different joint optimizer layout)')
                sched.load_state_dict(state)
                if conversion is not None:
                    self._sync_scheduler_lr(sched)
        elif payload.get('scheduler') is not None and self._scheduler is not None:
            self._scheduler.load_state_dict(
                self._convert_scheduler_state(payload['scheduler'], conversion))
            if conversion is not None:
                self._sync_scheduler_lr(self._scheduler)

        if payload.get('runner') is not None:
            runner_state = payload['runner']
            if conversion is not None:
                runner_state = self._convert_runner_state(
                    runner_state, conversion)
            self._pending_runner_state = runner_state
            if self._runner is not None:
                self._runner.load_state_dict(self._pending_runner_state)
                self._pending_runner_state = None

    def _restore_engram_tables(self, engram_metas: Dict[str, Optional[dict]],
                              engram_shards: Optional[Dict[str, Optional[dict]]] = None):
        '''Restore (sharded) tables from a checkpoint.

        Single process: metadata holds the full table saved by rank0, so ``import_tables`` directly.
        Multi-process sharding: by default only rank0's metadata carries the full table; rank0 broadcasts it,
        each rank slices its own shard, so checkpoints are world_size independent.
        With ``sharded_checkpoint`` each rank saved its local shard, so load it with
        ``load_checkpoint_shard`` (requires matching world size).
        '''
        modules = dict(self._engram_modules())
        shards = engram_shards or {}
        try:
            import torch.distributed as dist
        except ImportError:
            dist = None
        distributed = (
            dist is not None and dist.is_available() and dist.is_initialized()
            and dist.get_world_size() > 1
        )
        for name, module in modules.items():
            shard = shards.get(name)
            if shard is not None:
                module.load_checkpoint_shard(shard)
                continue
            meta = engram_metas.get(name)
            if distributed and meta is not None:
                # Rank0's metadata is the only rank whose ``tables`` field is populated.
                # Broadcast for unsharded (replicated) tables too: with per-rank ZeRO
                # checkpoints rank>0 loads its own file whose Engram metadata has no table,
                # so without the broadcast non-zero ranks would silently keep stale/init tables.
                if module.is_sharded:
                    shape = (
                        module.global_num_tables,
                        module.config.table_size,
                        module.config.head_dim,
                    )
                else:
                    shape = tuple(module.tables.shape)
                if dist.get_rank() == 0:
                    if meta.get('tables') is None:
                        raise RuntimeError(
                            f'engram {name!r}: rank0 checkpoint has no table metadata'
                        )
                    full = meta['tables'].to(module.tables.device)
                else:
                    full = torch.empty(
                        shape,
                        dtype=module.tables.dtype, device=module.tables.device,
                    )
                dist.broadcast(full, src=0)
                module.import_tables(full)
            elif meta is not None:
                module.load_checkpoint_meta(meta)

    def _sync_engram_tables(self):
        '''Prepare for sharded save/load: make every rank's table contents identical (no-op without dist).

        By default rank0 writes the full table; if ranks loaded/updated tables out of sync during
        training, overwrite the group with rank0's copy. Single process just exports/imports once,
        validating that the export/import path works.
        '''
        modules = self._engram_modules()
        if not modules:
            return
        try:
            import torch.distributed as dist
        except ImportError:
            dist = None
        if not (dist is not None and dist.is_available() and dist.is_initialized()
                and dist.get_world_size() > 1):
            for _, module in modules:
                if hasattr(module, 'export_tables'):
                    module.import_tables(module.export_tables())
            return
        for _, module in modules:
            if not hasattr(module, 'export_tables'):
                continue
            if dist.get_rank() == 0:
                full = module.export_tables()
            else:
                full = torch.empty(
                    (module.global_num_tables, module.config.table_size,
                     module.config.head_dim),
                    dtype=module.tables.dtype, device=module.tables.device,
                )
            dist.broadcast(full, src=0)
            module.import_tables(full)

    def save_checkpoint(self, path: str, wait: bool = True, **kwargs) -> str:
        '''Save a checkpoint; with sharding the filename gains ``.rank{rank}`` so ranks do not collide.

        The ``sharded_checkpoint`` path does no gather: each rank serialises its own
        table shard; the default path still gathers the full table on rank0 via ``checkpoint_meta()``.
        ZeRO-1 optimizer shards always require per-rank files, independent of Engram table
        sharding, so ``distributed_optimizer=True`` also gets the suffix.
        Returns the actual written path (differs from the input when sharded) for callback bookkeeping.
        '''
        return super().save_checkpoint(self._rank_checkpoint_path(path), wait=wait, **kwargs)

    def load_checkpoint(self, path: str, strict: bool = True) -> None:
        # ZeRO optimizer state is rank-local: a non-sharded file is never a valid substitute.
        # For table-only sharding, a base file may still exist (older full-table checkpoint),
        # so fall back to it when the rank file is absent.
        path = self._resolve_checkpoint_path(
            path, require_rank_file=self._zero_checkpoint_sharded())
        super().load_checkpoint(path, strict=strict)

    # ------------------------------------------------------------ train (auto-resume)
    def _auto_resume_path(self) -> Optional[str]:
        '''Locate a resumable last.pt (each rank has its own file in sharded mode).'''
        base = os.path.join(self._config.ckpt_dir, 'last.pt')
        rank, _ = self._distributed_rank_world()
        if self._zero_checkpoint_sharded():
            # A non-sharded last.pt is invalid for a rank-local ZeRO optimizer state.
            candidate = f'{base}.rank{rank}.pt'
            return candidate if os.path.exists(candidate) else None
        if self._checkpoint_rank_sharded():
            candidate = f'{base}.rank{rank}.pt'
            if os.path.exists(candidate):
                return candidate
        return base if os.path.exists(base) else None

    def train(
        self,
        dataset: List[Any],
        num_epochs: int = 1,
        steps_per_epoch: Optional[int] = None,
        batch_fn: Optional[Callable[[List[Any]], Iterator[Any]]] = None,
        use_amp: bool = False,
        eval_every_epochs: Optional[int] = None,
        eval_dataset: Optional[List[Any]] = None,
        resume_from: Optional[str] = None,
        prefetch_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        # ---- internalised checkpointing: auto-load last.pt when resume_from is absent ----
        if resume_from is None:
            auto = self._auto_resume_path()
            if auto is not None:
                resume_from = auto
                print(f'[*] Auto-resuming from {auto}')
            else:
                print(f'[*] No checkpoint at {self._config.ckpt_dir}/last.pt, starting from scratch.')

        if self._progress_cb is not None:
            self._progress_cb.num_epochs = num_epochs
        if prefetch_batches is None:
            prefetch_batches = int(getattr(self, '_prefetch_batches', 0) or 0)

        return super().train(
            dataset,
            num_epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            batch_fn=batch_fn,
            use_amp=use_amp,
            eval_every_epochs=eval_every_epochs,
            eval_dataset=eval_dataset,
            resume_from=resume_from,
            prefetch_batches=prefetch_batches,
        )

    # ------------------------------------------------------------ safety save
    # ------------------------------------------------------------ evaluation / cleanup
    def evaluate(self, dataset=None):
        if dataset is None:
            return {}
        from codon.distributed import rank_world, shard_by_rank
        rank, world = rank_world()
        if world > 1 and isinstance(dataset, (list, tuple)):
            dataset = shard_by_rank(dataset, rank, world)
        was_training = self._model.training
        self._model.eval()
        ce_chunk = int(getattr(self, '_ce_chunk_size', 0) or 0)
        fused = getattr(self, '_fused_linear_ce', False)
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        n = 0
        try:
            with torch.no_grad(), torch.autocast(device_type=self.device.type,
                                                 dtype=self._amp_dtype()):
                for item in dataset:
                    model_kwargs, labels = self._unpack_batch(item)
                    model_kwargs = self._add_document_ids(model_kwargs)
                    model_kwargs = {k: self._to_device(v, self.device) for k, v in model_kwargs.items()}
                    labels = labels.to(self.device)
                    if fused:
                        output: CausalLanguageModelOutput = self.model(
                            **model_kwargs, return_last_hidden=True)
                        if output.last_hidden_state is None:
                            raise RuntimeError(
                                'fused_linear_ce is enabled but the model returned no last_hidden_state')
                        proj = self._model.proj_out
                        loss = fused_linear_cross_entropy(
                            output.last_hidden_state, proj.weight, labels,
                            getattr(proj, 'bias', None), ignore_index=-100,
                            chunk_size=getattr(self, '_fused_ce_chunk_size', 1024))
                    else:
                        output = self.model(**model_kwargs)
                        if ce_chunk > 0:
                            loss = chunked_cross_entropy(
                                output.logits, labels,
                                ignore_index=-100, chunk_size=ce_chunk)
                        else:
                            loss = F.cross_entropy(
                                output.logits.view(-1, output.logits.size(-1)), labels.view(-1))
                    # accumulate on-device; one host sync at the end
                    total = total + loss.detach().to(torch.float64) * labels.numel()
                    n += labels.numel()
        finally:
            if was_training:
                self._model.train()
        return {'loss/eval': float(total / max(n, 1))}

    def teardown(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
