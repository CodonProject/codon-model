from codon import *
from codon.config import field, configclass
from codon.pipeline.base import (
    BasicPipeline, move_to_device, resolve_compile_mode,
    slice_batch_value, split_chunk_slices,
)
from codon.pipeline.callback import Callback
from codon.pipeline.callbacks import AutoCheckpoint, ProgressBar
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput
from codon.block.engram import Engram
from codon.optim import build_adamw, Muon, RowSparseAdam
from codon.loss.cross_entropy import chunked_cross_entropy
from codon.utils.plan import ContextTrainingPlanner, StatefulPlanRunner, Stage, TrainingPlan

import math
import inspect

from tqdm import tqdm


# =========================================================================
# 1. Configuration (replaces build_config)
# =========================================================================

@configclass
class PretrainConfig:
    # ---- model ----
    compiled: bool = field(default=True)
    # Hand the whole "forward + CE/aux loss + backward" to torch.compile (off by default).
    # Use either this or compiled: compile_step covers more and compiles cheaper the first time
    # (2.8 s vs 14.9 s on an 8-layer MotifA1); measured fwd+bwd 1.23x / whole step 1.79x.
    compile_step: bool = field(default=False)
    # torch.compile mode: 'default' | 'reduce-overhead' | 'max-autotune' | 'auto'.
    # 'auto' picks reduce-overhead for dispatch-bound HyperStack stacks on CUDA and
    # keeps 'default' for dense GQA stacks (CUDA-graph autograd crash there).
    # 'reduce-overhead' amortises launch cost with CUDA Graphs and helps dispatch-bound stacks
    # (HyperStack: ~20k kernels per step) the most: 1.2x on 8-layer MotifA1,
    # 270->85 ms per step (3.2x) for 2 HyperStack blocks (340.9M) at L=512.
    # But combined with GQA flash-attn backward it crashes CUDA on this 8 GB machine (dense models),
    # so the default stays 'default'; callers opt in explicitly.
    compile_mode: str = field(default='default')
    # Recompute each decoder layer in backward (activation memory vs ~20-30% step time).
    gradient_checkpointing: bool = field(default=False)
    # Token-chunked cross entropy (0 = plain F.cross_entropy). Reduces the peak
    # [tokens, vocab] softmax/log-softmax allocation on large-vocabulary models.
    ce_chunk_size: int = field(default=0)
    # Background batch prefetch depth for the training loop (0 = disabled). CPU
    # tensors are pinned and copied with non_blocking=True when available.
    prefetch_batches: int = field(default=0)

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
    # AdamW uses the fused CUDA implementation (multi-tensor, 2.8x per step; slightly more memory).
    # None = auto (on when all params are on CUDA, fall back on failure).
    optimizer_fused: Optional[bool] = field(default=None)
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

    # ---- Muon (2D/4D backbone weights; embeddings/1D/norm stay on AdamW) ----
    use_muon: bool = field(default=False)
    muon_momentum: float = field(default=0.95)
    muon_lr_multiplier: float = field(default=1.0)
    muon_ns_steps: int = field(default=5)

    # ---- checkpoints (internalised) ----
    ckpt_dir: str = field(default='./ckpt')
    save_every_steps: int = field(default=2000)
    keep_last: int = field(default=3)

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
        self._model_compiled: Optional[CausalLanguageModel] = (
            torch.compile(self._model, dynamic=True,
                          mode=getattr(config, 'compile_mode', 'default'))
            if config.compiled else None
        )
        self._tokenizer = tokenizer
        self._config = config
        self._eos_id = tokenizer.fast_tokenizer.eos_token_id

        # ---- built lazily (filled by setup / iterate_epochs) ----
        self._plan = None
        self._total_steps = 0
        self._optimizers: Dict[str, torch.optim.Optimizer] = {}
        self._schedulers: Dict[str, torch.optim.lr_scheduler.LRScheduler] = {}
        self._optimizer = None    # alias of 'backbone' for legacy calls
        self._scheduler = None    # alias of 'backbone' for legacy calls
        self._engram_table_ids: set = set()
        self._dataset = None
        self._runner = None
        self._step_fn = None
        self._accepts_doc_ids: Optional[bool] = None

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

    # ------------------------------------------------------------ setup
    def setup(self):
        self._model = self._model.to(self.device)
        if getattr(self._config, 'gradient_checkpointing', False):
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
        batch_size = max(1, cfg.global_batch_tokens // effective_len)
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

        engrams = self._engram_modules()
        table_ids = {id(mod.tables) for _, mod in engrams}
        self._engram_table_ids = table_ids

        dense_named: List[tuple] = []
        table_params: List[torch.Tensor] = []
        for name, param in self._model.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in table_ids:
                table_params.append(param)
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
        optimizers['backbone'] = build_adamw(
            [
                {'params': decay, 'weight_decay': cfg.weight_decay},
                {'params': no_decay, 'weight_decay': 0.0},
            ],
            lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
            fused=getattr(cfg, 'optimizer_fused', None),
        )
        if muon_params:
            optimizers['muon'] = Muon(
                muon_params,
                lr=cfg.learning_rate * cfg.muon_lr_multiplier,
                momentum=cfg.muon_momentum,
                ns_steps=cfg.muon_ns_steps,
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
        self._runner = StatefulPlanRunner(self._plan, dataset, self._eos_id)
        if self._pending_runner_state is not None:
            self._runner.load_state_dict(self._pending_runner_state)
            self._pending_runner_state = None

    def iterate_epochs(self, dataset):
        '''One "epoch" == one full pass over the plan (single Fixed stage by default; Foundation -> Expansion_* -> Stabilization with progressive_context=True).'''
        self._ensure_runner(dataset)
        while True:
            yield self._runner
            self._runner = StatefulPlanRunner(self._plan, self._dataset, self._eos_id)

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
            output: CausalLanguageModelOutput = self.model(**model_kwargs)
            ce_chunk = int(getattr(self._config, 'ce_chunk_size', 0) or 0)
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
                mode = resolve_compile_mode(
                    getattr(self._config, 'compile_mode', 'default'),
                    model=self._model, device=self.device)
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

        if self._config.grad_clip_norm and self._config.grad_clip_norm > 0:
            dense = [p for p in self._model.parameters()
                     if p.requires_grad and id(p) not in self._engram_table_ids]
            if dense:
                torch.nn.utils.clip_grad_norm_(dense, self._config.grad_clip_norm)
        if (self._config.engram_clip_norm
                and self._config.engram_clip_norm > 0):
            self._clip_table_grads(self._config.engram_clip_norm)

        for optimizer in self._optimizers.values():
            optimizer.step()
        for scheduler in self._schedulers.values():
            scheduler.step()

        return {
            'loss/train': float(total_loss / total_tokens.clamp(min=1)),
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
        # Restore tables independently of model state: old/trimmed checkpoints may lack model state
        # while still carrying engram tables, so do not skip them.
        if engram_metas or engram_shards:
            self._restore_engram_tables(engram_metas, engram_shards)

        optimizers = payload.get('optimizers')
        if optimizers is not None:
            for name, state in optimizers.items():
                if name in self._optimizers:
                    self._optimizers[name].load_state_dict(state)
        elif payload.get('optimizer') is not None and self._optimizer is not None:
            # legacy checkpoint (single optimizer).
            self._optimizer.load_state_dict(payload['optimizer'])

        schedulers = payload.get('schedulers')
        if schedulers is not None:
            for name, state in schedulers.items():
                if name in self._schedulers:
                    self._schedulers[name].load_state_dict(state)
        elif payload.get('scheduler') is not None and self._scheduler is not None:
            self._scheduler.load_state_dict(payload['scheduler'])

        if payload.get('runner') is not None:
            self._pending_runner_state = payload['runner']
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
            if distributed and module.is_sharded:
                if dist.get_rank() == 0:
                    if meta is None or meta.get('tables') is None:
                        raise RuntimeError(
                            f'engram {name!r}: rank0 checkpoint has no table metadata'
                        )
                    full = meta['tables'].to(module.tables.device)
                else:
                    full = torch.empty(
                        (module.global_num_tables, module.config.table_size,
                         module.config.head_dim),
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

    def save_checkpoint(self, path: str, wait: bool = True) -> str:
        '''Save a checkpoint; with sharding the filename gains ``.rank{rank}`` so ranks do not collide.

        The ``sharded_checkpoint`` path does no gather: each rank serialises its own
        table shard; the default path still gathers the full table on rank0 via ``checkpoint_meta()``.
        Returns the actual written path (differs from the input when sharded) for callback bookkeeping.
        '''
        if self._sharded_checkpoint_enabled():
            try:
                import torch.distributed as dist
                if dist.is_available() and dist.is_initialized():
                    path = f'{path}.rank{dist.get_rank()}.pt'
            except ImportError:
                pass
        return super().save_checkpoint(path, wait=wait)

    def load_checkpoint(self, path: str, strict: bool = True) -> None:
        super().load_checkpoint(path, strict=strict)

    # ------------------------------------------------------------ train (auto-resume)
    def _auto_resume_path(self) -> Optional[str]:
        '''Locate a resumable last.pt (each rank has its own file in sharded mode).'''
        base = os.path.join(self._config.ckpt_dir, 'last.pt')
        if self._sharded_checkpoint_enabled():
            rank = 0
            try:
                import torch.distributed as dist
                if dist.is_available() and dist.is_initialized():
                    rank = dist.get_rank()
            except ImportError:
                pass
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
            prefetch_batches = int(getattr(self._config, 'prefetch_batches', 0) or 0)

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
        was_training = self._model.training
        self._model.eval()
        total, n = 0.0, 0
        try:
            with torch.no_grad(), torch.autocast(device_type=self.device.type,
                                                 dtype=self._amp_dtype()):
                for item in dataset:
                    model_kwargs, labels = self._unpack_batch(item)
                    model_kwargs = self._add_document_ids(model_kwargs)
                    model_kwargs = {k: self._to_device(v, self.device) for k, v in model_kwargs.items()}
                    labels = labels.to(self.device)
                    output: CausalLanguageModelOutput = self.model(**model_kwargs)
                    loss = F.cross_entropy(
                        output.logits.view(-1, output.logits.size(-1)), labels.view(-1))
                    total += float(loss) * labels.numel()
                    n += labels.numel()
        finally:
            if was_training:
                self._model.train()
        return {'loss/eval': total / max(n, 1)}

    def teardown(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
