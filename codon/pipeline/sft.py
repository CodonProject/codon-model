from codon import *
from codon.config import field, configclass
from codon.pipeline.base import (
    BasicPipeline, move_to_device, resolve_compile_mode, select_model_kwargs,
    slice_batch_value, split_chunk_slices, enable_auto_kda_compile,
    resolve_ce_chunk_size, resolve_gradient_checkpointing,
    resolve_prefetch_batches, resolve_fused_linear_ce,
)
from codon.pipeline.callback import Callback
from codon.pipeline.callbacks import AutoCheckpoint, ProgressBar
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput
from codon.optim import RowSparseAdam, build_adamw
from codon.loss.cross_entropy import chunked_cross_entropy, fused_linear_cross_entropy
from codon.utils.tokens import PackedTokenizer
from codon.utils.media import modal_config
from codon.block.engram import Engram

from typing import Any, Dict, List, Optional, Union
from tqdm import tqdm


_LoraTarget = Union[str, type, List[Union[str, type]]]


class _LazyRankShard:
    '''Lazy rank-local view over a map-style stage dataset (world > 1).

    Materialising ``[dataset[i] for i in range(rank, n, world)]`` up front
    forces every local batch (including CodonSFT session encoding) to be built
    at setup()/epoch start, and it also computes batches that may never be
    consumed (``steps_per_epoch`` cap, interruption).  This view builds each
    batch on first access instead.  With ``pad=True`` the local indices are
    cycled to ``ceil(len(dataset) / world)`` positions exactly like
    :func:`codon.distributed.shard_by_rank`.
    '''

    def __init__(self, dataset: Any, rank: int, world: int, *, pad: bool = False):
        self.dataset = dataset
        self.rank = int(rank)
        self.world = max(1, int(world))
        self._indices = range(self.rank, len(dataset), self.world)
        local = len(self._indices)
        target = (len(dataset) + self.world - 1) // self.world if local else 0
        self._length = max(local, target) if (pad and local) else local

    def __len__(self) -> int:
        return self._length

    def _local_index(self, i: int) -> int:
        n = len(self._indices)
        if i >= n:
            i = (i - n) % n
        return self._indices[i]

    def __getitem__(self, i: int):
        if i < 0:
            i += self._length
        if i < 0 or i >= self._length:
            raise IndexError(f'index {i} out of range for {self._length} local batches')
        return self.dataset[self._local_index(i)]

    def __iter__(self):
        for i in range(self._length):
            yield self[i]


@configclass
class LoRAConfig:
    '''LoRA injection config internalised by SFTPipeline; when enabled, setup() injects it and freezes the backbone.'''
    enabled: bool = field(default=True)
    target: str = field(default='all-linear')                     # 'all-linear' | 'attn' | 'mlp' | 'expert' | 'qkv'
    target_modules: Optional[_LoraTarget] = field(default=None)   # explicit target override: type / name / family (may be a list)
    include: Optional[List[str]] = field(default=None)            # module path must contain one of these fragments to be injected
    exclude: Optional[List[str]] = field(default_factory=lambda: ['proj_out', 'moe.gate'])  # skip when a fragment matches
    module_exclude: Optional[List[Any]] = field(default=None)     # exclude whole modules by path substring / type / nn.Module instance
    r: int = field(default=8)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)
    gate: bool = field(default=False)
    dora: bool = field(default=False)
    gradient_checkpointing: bool = field(default=False)
    lr_multiplier: float = field(default=1.0)        # LoRA parameter LR multiplier (>1 adapts faster, may be <1)
    weight_decay: Optional[float] = field(default=None)  # None = inherit SFTConfig.weight_decay
    save_merged: bool = field(default=False)         # additionally export merged full weights at stage/final (besides the adapter)


@configclass
class SFTConfig:
    # None = auto: compile the model on CUDA, stay eager on CPU. Explicit True/False wins.
    compiled: Optional[bool] = field(default=None)
    # Compile only "forward + shifted CE/aux loss + backward", the SFT twin of PretrainConfig.compile_step:
    # A1 8L, B=2, L=1024, bf16: 93.2 ms -> 54.6 ms/step (~1.7x), first compile ~3 s.
    compile_step: bool = field(default=False)
    compile_mode: str = field(default='default')     # 'default' | 'reduce-overhead' | 'max-autotune' | 'auto'
    # Recompute decoder layers in backward (activation memory vs ~20-30% step time).
    # None = auto: enabled only on CUDA when the estimated training memory exceeds
    # the free budget; True/False force it.
    gradient_checkpointing: Optional[bool] = field(default=None)
    # Token-chunked shifted cross entropy (0 = single non-copy 3-D cross_entropy call).
    # None = auto: chunk when the full [tokens, vocab] logits are large (>32 MiB);
    # 0 = force off; >0 = fixed token chunk.
    ce_chunk_size: Optional[int] = field(default=None)
    # Fused linear cross-entropy (skip LM-head projection; chunked linear + CE).
    # None = auto (CUDA on supported models), False = off, True = force on.
    fused_linear_ce: Optional[bool] = field(default=None)
    # Background batch prefetch depth for the training loop (0 = disabled).
    # None = auto: 2 on CUDA, 0 on CPU.
    prefetch_batches: Optional[int] = field(default=None)

    # ---- optimizer ----
    learning_rate: float = field(default=5e-5)
    weight_decay: float = field(default=0.01)
    # Fused AdamW (2.8x per step on CUDA); None = auto, falls back on failure.
    optimizer_fused: Optional[bool] = field(default=None)
    # Gradient accumulation: micro-batches along dim 0, step once after n backwards.
    grad_accum_steps: int = field(default=1)
    warmup_steps: int = field(default=100)
    lr_min_ratio: float = field(default=0.1)        # cosine floor = lr_min_ratio * peak
    grad_clip_norm: float = field(default=1.0)
    # ZeRO-1: shard optimizer state across ranks (requires torch.distributed initialized).
    # Dense parameters are sharded; routed EP experts and Engram tables stay in their own optimizers.
    distributed_optimizer: bool = field(default=False)

    # ---- checkpoints (internalised) ----
    ckpt_dir: str = field(default='./sft_ckpt')
    save_every_steps: int = field(default=2000)
    keep_last: int = field(default=3)
    # Streaming sharded checkpoints (directory per checkpoint, bounded CPU-memory
    # shards written by the background saver when save_every_steps uses wait=False).
    stream_shards: bool = field(default=False)

    # ---- progress bar ----
    use_progress: bool = field(default=True)

    # ---- chat probe (run_chat_turn) ----
    probe_prompts: List[str] = field(default_factory=lambda: [
        '用一句话解释什么是注意力机制。',
        'Translate to English: 今天天气真好。',
        'Write a haiku about the ocean.',
    ])
    probe_every_steps: int = field(default=2000)
    probe_max_new_tokens: int = field(default=128)
    probe_temperature: float = field(default=0.8)

    # ---- LoRA adapters ----
    # True = default LoRAConfig; False/None = plain full-parameter SFT; a LoRAConfig(...) customises it.
    lora: Optional[Union[LoRAConfig, bool]] = field(default=None)
    aux_weight: float = field(default=1.0)             # loss = CE + aux_weight * aux_loss (1.0 keeps the previous behaviour)

    # ---- dataset declaration (stage internalisation): without stages the pipeline builds them via build_sft_stages ----
    stage_specs: List[Dict[str, Any]] = field(default_factory=list)  # [{name, folder, epochs, ckpt}, ...]
    pad_length: int = field(default=2048)
    batch_size: int = field(default=8)
    dataset_cls: Optional[type] = field(default=None)                # None = CodonSFT (default); pass MotifSFT explicitly for the old behaviour
    dataset_kwargs: Dict[str, Any] = field(default_factory=dict)     # forwarded to the dataset class: two_turn_prob/three_turn_prob/system_prompts/pattern/recursive/seed


def _resolve_sft_compile(config: SFTConfig, device: Any) -> bool:
    '''Resolve ``SFTConfig.compiled`` (None = auto: CUDA only).'''
    if config.compiled is not None:
        return bool(config.compiled)
    try:
        dev_type = torch.device(device).type
    except (TypeError, RuntimeError):
        dev_type = ''
    return bool(torch.cuda.is_available() and dev_type == 'cuda')


def _coerce_lora_config(lora: Any) -> Optional[LoRAConfig]:
    '''Normalise SFTConfig.lora (bool / LoRAConfig / None) into Optional[LoRAConfig].'''
    if lora is None or lora is False:
        return None
    if lora is True:
        return LoRAConfig()          # enabled defaults to True
    if isinstance(lora, LoRAConfig):
        return lora
    raise TypeError(
        f'SFTConfig.lora must be bool or a LoRAConfig instance, got {type(lora).__name__}')


@dataclass
class SFTStage:
    name: str
    dataset: Any                    # MotifSFT (__getitem__ returns a pre-batched dict)
    epochs: int = 1
    ckpt: Optional[str] = None      # save_pretrained to this path at stage end


def build_sft_stages(stage_specs, tokenizer, pad_length, batch_size, dataset_cls=None,
                     patch_size=None, audio_pool_stride=None, **ds_kwargs):
    '''stage_specs: [{name, folder, epochs, ckpt}, ...] -> List[SFTStage]
    dataset_cls: dataset class, defaults to codon.utils.data.sft.CodonSFT (auto-detects MotifSFT rows /
    session / messages / parquet mixed formats); pass codon.motif.data.MotifSFT explicitly for the old behaviour.

    patch_size / audio_pool_stride: expansion params for multimodal placeholders (usually derived by the pipeline,
    16 / 8 for chord). Injected only when the dataset class declares both parameters; custom datasets are untouched.
    '''
    from codon.data.sft import CodonSFT
    cls = dataset_cls or CodonSFT

    optional = {}
    if patch_size is not None:
        optional['patch_size'] = patch_size
    if audio_pool_stride is not None:
        optional['audio_pool_stride'] = audio_pool_stride
    if optional:
        accepted = _accepted_init_params(cls)
        for key, value in optional.items():
            if accepted is None or key in accepted:
                ds_kwargs.setdefault(key, value)

    stages = []
    for s in stage_specs:
        ds = cls(
            folder=s['folder'],
            tokenizer=tokenizer,
            pad_length=pad_length,
            batch_size=batch_size,
            **ds_kwargs,
        )
        stages.append(SFTStage(
            name=s['name'],
            dataset=ds,
            epochs=s.get('epochs', 1),
            ckpt=s.get('ckpt'),
        ))
    return stages


def _accepted_init_params(cls) -> Optional[set]:
    '''Parameter names the dataset ``__init__`` accepts; None when it takes ``**kwargs`` or is not inspectable.'''
    import inspect
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return set(params)


class _ProgressBar(ProgressBar):
    '''SFT progress bar: shows the current stage name.'''

    def __init__(self, pipeline):
        super().__init__(pipeline, desc='SFT Training')

    def _postfix(self, pipeline, metrics):
        return {'Stage': getattr(pipeline.current_stage, 'name', '?')}


class _AutoCheckpoint(AutoCheckpoint):
    '''Periodic last.pt + save_pretrained at stage end + final on success + emergency save on interrupt/crash.'''

    def __init__(self, pipeline, directory, every_steps, keep_last=3,
                 stream_shards=False):
        super().__init__(pipeline, directory, every_steps, keep_last=keep_last,
                         stream_shards=stream_shards)
        self._stage_epoch_count = 0

    def _save_stage_ckpt(self, pipeline):
        '''All epochs of a stage finished -> export that stage's weights (the reference script's save_pretrained).'''
        stage = pipeline.current_stage
        if stage is None or not stage.ckpt:
            return
        try:
            pipeline.save_stage(stage)
            tqdm.write(f'[*] Stage [{stage.name}] saved -> {stage.ckpt}')
        except Exception as e:
            tqdm.write(f'[!] Failed to save stage ckpt {stage.ckpt}: {e}')

    def on_epoch_end(self, pipeline):
        stage = pipeline.current_stage
        if stage is None:
            return
        self._stage_epoch_count += 1
        if self._stage_epoch_count >= stage.epochs:
            self._save_stage_ckpt(pipeline)
            self._stage_epoch_count = 0


class _ChatProbe(Callback):
    '''Run run_chat_turn for each entry of probe_prompts (the reference script's Chat Probe).'''

    def __init__(self, pipeline, prompts, every_steps, max_new_tokens, temperature):
        self.pipeline = pipeline
        self.prompts = list(prompts) if prompts else []
        self.every = every_steps
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def _run(self):
        if not self.prompts:
            return
        from codon.kit.train import run_chat_turn
        step = self.pipeline.state.global_step
        tqdm.write(f'\n===== [Chat Probe @ step {step}] =====')
        for prompt in self.prompts:
            try:
                run_chat_turn(
                    self.pipeline.model,
                    self.pipeline._tokenizer,
                    self.pipeline.device,
                    step=step,
                    user_prompt=prompt,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
            except Exception as e:
                tqdm.write(f'[!] Chat probe failed for {prompt!r}: {e}')
        tqdm.write('=' * 56)

    def on_train_start(self, pipeline):
        self._run()                                   # run once at start (including after resume)

    def on_step_end(self, pipeline, metrics):
        if self.every and pipeline.state.global_step % self.every == 0:
            self._run()


class SFTPipeline(BasicPipeline):
    def __init__(
        self,
        model: CausalLanguageModel,
        tokenizer: PackedTokenizer,
        stages: Optional[List[SFTStage]] = None,
        config: SFTConfig = None,
        device=None,
        callbacks=None,
        seed=None,
    ):
        # stage internalisation: when stages are omitted, build them from SFTConfig.stage_specs/pad_length/batch_size,
        # keeping explicit stages + config calls fully compatible.
        if config is None:
            raise ValueError('SFTPipeline requires config=SFTConfig(...).')
        device = model.device if not device else device
        super().__init__(device, callbacks, seed)
        self.callbacks = list(self.callbacks)

        self._model = model
        self._compiled_enabled = _resolve_sft_compile(config, device)
        self._model_compiled: Optional[CausalLanguageModel] = (
            torch.compile(self._model, dynamic=True) if self._compiled_enabled else None
        )
        self._tokenizer = tokenizer
        self._config = config
        self._stages: List[SFTStage] = (
            list(stages) if stages is not None else self._build_stages_from_config()
        )
        self._current_stage: Optional[SFTStage] = None

        # ---- LoRA adapter state (lora accepts True/False/LoRAConfig, normalised) ----
        self._lora_cfg: Optional[LoRAConfig] = _coerce_lora_config(config.lora)
        self._lora_active: bool = bool(self._lora_cfg is not None and self._lora_cfg.enabled)
        self._aux_weight: float = config.aux_weight if config is not None else 1.0

        self._total_steps: int = 0
        self._optimizer = None
        self._scheduler = None
        self._optimizers: Dict[str, Any] = {}
        self._schedulers: Dict[str, Any] = {}
        self._engram_table_ids = set()
        self._ep_expert_ids = set()
        self._zero_manages_clipping = False
        self._step_fn = None                            # lazy compile_step wrapper
        self._trainable_params: List[Any] = []          # clip_grad_norm_ touches trainable params only

        # Resolve auto training defaults once (explicit values win; None = auto).
        self._gradient_checkpointing = resolve_gradient_checkpointing(
            getattr(config, 'gradient_checkpointing', None),
            model=self._model, device=self.device,
            batch_size=getattr(config, 'batch_size', 1) or 1,
            seq_len=getattr(config, 'pad_length', None) or None,
        )
        self._ce_chunk_size = resolve_ce_chunk_size(
            getattr(config, 'ce_chunk_size', None),
            model=self._model,
            batch_size=getattr(config, 'batch_size', 1) or 1,
            seq_len=getattr(config, 'pad_length', None) or None,
        )
        self._fused_linear_ce = resolve_fused_linear_ce(
            getattr(config, 'fused_linear_ce', None),
            model=self._model, device=self.device)
        self._fused_ce_chunk_size = self._ce_chunk_size or 1024
        self._prefetch_batches = resolve_prefetch_batches(
            getattr(config, 'prefetch_batches', None), device=self.device)
        self._kda_auto_compile = {'compile_forward': 0, 'compile_train': 0}
        if (getattr(config, 'compile_mode', 'default') == 'auto'
                and not getattr(config, 'compile_step', False)
                and not self._compiled_enabled):
            # compile_mode='auto' without whole-model/step compilation: let KDA
            # layers opt into their own compiled forward/training path.
            self._kda_auto_compile = enable_auto_kda_compile(self._model)

        # resume: base load_checkpoint runs before setup(), so buffer the payload
        self._pending_payload: Optional[Dict[str, Any]] = None

        # ---- inject built-in callbacks ----
        self._progress_cb = None
        self._ckpt_cb = None
        self._probe_cb = None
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
        if config.probe_every_steps:
            self._probe_cb = _ChatProbe(
                pipeline=self, prompts=config.probe_prompts,
                every_steps=config.probe_every_steps,
                max_new_tokens=config.probe_max_new_tokens,
                temperature=config.probe_temperature,
            )
            self.callbacks.append(self._probe_cb)

    def _build_stages_from_config(self) -> List[SFTStage]:
        '''Build dataset stages from SFTConfig.stage_specs / pad_length / batch_size / dataset_kwargs.'''
        cfg = self._config
        specs = list(cfg.stage_specs or [])
        if not specs:
            raise ValueError(
                'SFTPipeline needs explicit stages=... or stage_specs in SFTConfig '
                '(e.g. [{"name","folder","epochs","ckpt"}]) to build datasets automatically.')
        ds_kwargs = dict(cfg.dataset_kwargs or {})
        # multimodal placeholder params derived from the model (chord: patch 16 / audio pool 8); dataset_kwargs wins
        patch_size, audio_pool_stride, _ = modal_config(self._model)
        return build_sft_stages(
            specs, self._tokenizer,
            pad_length=cfg.pad_length, batch_size=cfg.batch_size,
            dataset_cls=cfg.dataset_cls,
            patch_size=patch_size, audio_pool_stride=audio_pool_stride,
            **ds_kwargs,
        )

    @property
    def model(self) -> CausalLanguageModel:
        return self._model_compiled if self._model_compiled is not None else self._model

    @property
    def current_stage(self) -> Optional[SFTStage]:
        return self._current_stage

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @property
    def current_lr(self) -> float:
        return self._scheduler.get_last_lr()[0] if self._scheduler is not None else 0.0

    def optimizers(self):
        return dict(self._optimizers)

    def _assemble_lora(self) -> None:
        '''Inject LoRA per LoRAConfig and freeze the backbone. Idempotent: if already injected, only freeze + consistency note.'''
        from codon.utils.lora import has_lora, count_lora
        cfg = self._lora_cfg
        if not has_lora(self._model):
            # loading base weights is model-assembly work done outside the pipeline; this only injects
            self._model = self._model.to(self.device)
            tm = cfg.target_modules if cfg.target_modules is not None else cfg.target
            self._model.inject_lora(
                tm,
                include=cfg.include,
                exclude=cfg.exclude,
                module_exclude=cfg.module_exclude,
                r=cfg.r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                gate=cfg.gate,
                dora=cfg.dora,
                gradient_checkpointing=cfg.gradient_checkpointing,
            )
        self._model.freeze_backbone()   # idempotent: freeze the backbone, unfreeze lora_/dora_ params
        stats = count_lora(self._model)
        print(f'[*] LoRA assembly: {stats["injected_modules"]} modules, '
              f'trainable {stats["trainable_params"]:,} params '
              f'(lora {stats["lora_params"]:,}), rank={stats["ranks"]}')

    def setup(self):
        from codon.distributed import init_from_env, is_initialized, rank_world
        if not is_initialized():
            init_from_env()
        if self._lora_active:
            self._assemble_lora()
        self._model = self._model.to(self.device)
        if self._gradient_checkpointing:
            self._model.set_checkpoint(True)
        # total steps = sum over stages of len(local rank shard) * epochs
        rank, world = rank_world()
        from codon.pipeline.parallel import ep_expert_param_ids
        pad = bool(getattr(self._config, 'distributed_optimizer', False)) or bool(
            ep_expert_param_ids(self._model))
        self._total_steps = 0
        for stage in self._stages:
            data = self._shard_stage_dataset(
                stage.dataset, rank, world, pad=pad)
            self._total_steps += len(data) * stage.epochs
        self._build_optimizer_and_scheduler()
        self._trainable_params = [
            p for p in self._model.parameters()
            if p.requires_grad and id(p) not in self._engram_table_ids]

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

    def _build_optimizer_and_scheduler(self):
        from codon.pipeline.parallel import (
            ep_expert_param_ids, require_distributed, wrap_zero)
        cfg = self._config
        total = self._total_steps
        warmup = max(1, min(cfg.warmup_steps, total - 1)) if total > 1 else 1
        base_lr = float(cfg.learning_rate)

        # 1-D params such as bias / LayerNorm get no weight decay; LoRA params use their own lr_multiplier / weight_decay
        lora_mult = self._lora_cfg.lr_multiplier if self._lora_active else 1.0
        lora_wd = cfg.weight_decay
        if self._lora_active and self._lora_cfg.weight_decay is not None:
            lora_wd = self._lora_cfg.weight_decay

        engram_modules = sorted(
            ((n, m) for n, m in self._model.named_modules() if isinstance(m, Engram)),
            key=lambda item: item[0])
        table_ids = {id(mod.tables) for _, mod in engram_modules}
        self._engram_table_ids = table_ids
        ep_ids = ep_expert_param_ids(self._model)
        self._ep_expert_ids = ep_ids

        decay_main, decay_lora, no_decay_main, no_decay_lora = [], [], [], []
        ep_params: List[torch.Tensor] = []
        table_params: List[torch.Tensor] = []
        for name, param in self._model.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in table_ids:
                table_params.append(param)
                continue
            if id(param) in ep_ids:
                ep_params.append(param)
                continue
            is_lora = ('lora_' in name or 'dora_' in name)
            one_d = (param.ndim <= 1 or 'norm' in name.lower())
            bucket = (no_decay_lora if is_lora else no_decay_main) if one_d else (decay_lora if is_lora else decay_main)
            bucket.append(param)

        param_groups = []
        if decay_main:
            param_groups.append({'params': decay_main, 'weight_decay': cfg.weight_decay, 'lr': cfg.learning_rate})
        if decay_lora:
            param_groups.append({'params': decay_lora, 'weight_decay': lora_wd, 'lr': cfg.learning_rate * lora_mult})
        if no_decay_main:
            param_groups.append({'params': no_decay_main, 'weight_decay': 0.0, 'lr': cfg.learning_rate})
        if no_decay_lora:
            param_groups.append({'params': no_decay_lora, 'weight_decay': 0.0, 'lr': cfg.learning_rate * lora_mult})

        optimizers: Dict[str, Any] = {}
        if param_groups:
            optimizers['main'] = build_adamw(
                param_groups,
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=cfg.weight_decay,
                fused=getattr(cfg, 'optimizer_fused', None),
            )
        if ep_params:
            # Routed experts are rank-local slices under EP: keep them outside ZeRO.
            optimizers['ep_experts'] = build_adamw(
                [{'params': ep_params, 'weight_decay': cfg.weight_decay, 'lr': cfg.learning_rate}],
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=cfg.weight_decay,
                fused=getattr(cfg, 'optimizer_fused', None),
            )
        if table_params:
            for _, module in engram_modules:
                module.config.sparse_grad = True
            optimizers['engram_tables'] = RowSparseAdam(
                table_params,
                lr=cfg.learning_rate * 5.0,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=0.0,
            )
        if not optimizers:
            raise RuntimeError('No trainable parameters: the backbone is frozen and no LoRA was injected. Check LoRAConfig / freeze state.')

        self._zero_manages_clipping = False
        if getattr(cfg, 'distributed_optimizer', False):
            require_distributed()
            if 'main' in optimizers:
                optimizers['main'] = wrap_zero(
                    optimizers['main'], grad_clip_norm=cfg.grad_clip_norm)
                self._zero_manages_clipping = True

        self._optimizers = optimizers
        denom = base_lr if base_lr > 0 else 1.0
        start_factor = max(1e-8, min(1.0, 1e-8 / denom))
        self._schedulers = {}
        for name, opt in optimizers.items():
            peak = max((float(g.get('lr', base_lr)) for g in opt.param_groups),
                       default=base_lr)
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                opt,
                start_factor=start_factor,
                end_factor=1.0,
                total_iters=warmup,
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt,
                T_max=max(1, total - warmup),
                eta_min=cfg.lr_min_ratio * peak,
            )
            self._schedulers[name] = torch.optim.lr_scheduler.SequentialLR(
                opt,
                schedulers=[warmup_sched, cosine_sched],
                milestones=[warmup],
            )
        # Legacy compatibility: _optimizer/_scheduler point at the main (dense) optimizer.
        self._optimizer = optimizers.get('main') or next(iter(optimizers.values()))
        self._scheduler = self._schedulers.get('main') or next(iter(self._schedulers.values()))

    @staticmethod
    def _shard_stage_dataset(dataset, rank: int, world: int, pad: bool = False):
        '''Rank ``rank`` owns every ``world``-th batch of the stage dataset.

        ``pad=True`` (used with ZeRO) cycles a rank's own batches up to
        ``ceil(len(dataset) / world)`` so all ranks run the same step count and
        collective ops inside the step stay in lockstep.
        '''
        if world <= 1:
            return dataset
        from codon.distributed import shard_by_rank
        if isinstance(dataset, (list, tuple)):
            return shard_by_rank(dataset, rank, world, pad=pad)
        try:
            len(dataset)
        except TypeError:
            return dataset
        # Map-style dataset: expose a lazy rank-local index view instead of
        # eagerly building every local batch when setup() asks for its length
        # or when an epoch starts.  list/tuple inputs keep their list return
        # (callers and tests rely on that).
        return _LazyRankShard(dataset, rank, world, pad=pad)

    @staticmethod
    def _epoch_to_stage_pos(epoch: int, stages: List[SFTStage]):
        '''Global epoch index -> (stage_idx, epoch_idx), used to skip finished stages when resuming.'''
        acc = 0
        for si, stage in enumerate(stages):
            for ei in range(stage.epochs):
                if acc == epoch:
                    return si, ei
                acc += 1
        return len(stages) - 1, stages[-1].epochs

    def iterate_epochs(self, dataset):
        '''Yield each stage's dataset one stage and one epoch at a time (each item is a batch).'''
        from codon.distributed import rank_world
        from codon.pipeline.parallel import ep_expert_param_ids
        rank, world = rank_world()
        # Pad rank-local shards to equal length whenever a step contains a
        # collective beyond DDP: ZeRO-1 (optimizer sync) or EP (expert all-to-all).
        pad = bool(getattr(self._config, 'distributed_optimizer', False)) or bool(
            ep_expert_param_ids(self._model))
        start_si, start_ei = self._epoch_to_stage_pos(self.state.epoch, self._stages)
        for si in range(start_si, len(self._stages)):
            stage = self._stages[si]
            start = start_ei if si == start_si else 0
            for _ in range(start, stage.epochs):
                self._current_stage = stage
                yield self._shard_stage_dataset(stage.dataset, rank, world, pad=pad)
        # if num_epochs exceeds the total stage epochs, start over (infinite loop)
        while True:
            for stage in self._stages:
                for _ in range(stage.epochs):
                    self._current_stage = stage
                    yield self._shard_stage_dataset(stage.dataset, rank, world, pad=pad)

    def _fwd_loss_bwd(self, model_kwargs, labels, loss_scale: float = 1.0):
        '''Forward + shifted CE/aux loss + backward; the whole function is compiled when ``compile_step`` is on.

        ``loss_scale`` serves gradient accumulation (backward scaled by this micro-batch's valid-token share),
        the returned CE stays unscaled so logging can weight by token count.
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
                    chunk_size=getattr(self, '_fused_ce_chunk_size', 1024),
                    shift=True)
            else:
                output = self.model(**model_kwargs)
                if ce_chunk > 0:
                    loss = chunked_cross_entropy(
                        output.logits, labels, ignore_index=-100,
                        chunk_size=ce_chunk, shift=True)
                else:
                    # Same as the reference script: cross-entropy after shifting.
                    # Passing the transposed 3-D view lets cross_entropy run over
                    # (N, C, d1) without copy-reshaping the whole [B*T, V] tensor.
                    loss = F.cross_entropy(
                        output.logits[:, :-1, :].transpose(1, 2), labels[:, 1:])
            if output.aux_loss is not None:
                loss = loss + self._aux_weight * output.aux_loss
        (loss * loss_scale).backward()
        return loss

    def _get_step_fn(self):
        '''Lazily built (compiled on the first train_step so setup does not wait).'''
        if self._step_fn is None:
            if getattr(self._config, 'compile_step', False):
                mode = resolve_compile_mode(
                    getattr(self._config, 'compile_mode', 'default'),
                    model=self._model, device=self.device)
                self._step_fn = torch.compile(
                    self._fwd_loss_bwd, dynamic=False, mode=mode)
            else:
                self._step_fn = self._fwd_loss_bwd
        return self._step_fn

    def train_step(self, batch):
        non_blocking = self.device.type == 'cuda'
        labels = batch['labels'].to(self.device, non_blocking=non_blocking)

        # multimodal batch fields (images / audios / *_patch_indices / attention_mask) pass through by forward signature;
        # text batches only yield input_ids (+ mask); custom models never see a TypeError from multimodal fields.
        model_kwargs = {
            key: move_to_device(value, self.device, non_blocking=non_blocking)
            for key, value in select_model_kwargs(self.model, batch).items()
        }

        for optimizer in self._optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        # ---- gradient accumulation: micro-batches along dim 0, one step after n backwards ----
        # scale each micro-batch loss by valid tokens of the micro-batch / of the batch before backward (after the shift,
        # the shifted labels are what CE counts; this matches one big batch).
        accum = max(1, int(getattr(self._config, 'grad_accum_steps', 1) or 1))
        batch_size = labels.shape[0]
        # On-device token statistics: avoid a GPU sync per micro-batch.
        valid_mask = (labels[:, 1:] != -100)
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

        from codon.pipeline.parallel import scale_ep_expert_grads, scale_sharded_table_grads
        scale_sharded_table_grads(self._model)
        if getattr(self._config, 'distributed_optimizer', False):
            # ZeRO's dense optimizer already averages replicated grads; routed
            # experts are rank-local so match DDP's 1/world averaging explicitly.
            scale_ep_expert_grads(self._model, self._ep_expert_ids)

        if self._config.grad_clip_norm and self._config.grad_clip_norm > 0:
            if self._zero_manages_clipping:
                ep_params = [p for p in self._model.parameters()
                             if p.requires_grad and id(p) in self._ep_expert_ids]
                if ep_params:
                    torch.nn.utils.clip_grad_norm_(ep_params, self._config.grad_clip_norm)
            else:
                trainable = self._trainable_params or [
                    p for p in self._model.parameters()
                    if p.requires_grad and id(p) not in self._engram_table_ids]
                if trainable:
                    torch.nn.utils.clip_grad_norm_(trainable, self._config.grad_clip_norm)
        for optimizer in self._optimizers.values():
            optimizer.step()
        for scheduler in self._schedulers.values():
            scheduler.step()

        return {
            # Deferred host sync: a device scalar, materialised lazily by
            # MetricsTracker / the progress bar / checkpoints.
            'loss/train': total_loss / total_tokens.clamp(min=1),
            'lr': self.current_lr,
        }

    def _lora_spec(self) -> Dict[str, Any]:
        '''Serialise the LoRA injection config, stored with the adapter for consistency checks.'''
        cfg = self._lora_cfg if self._lora_active else None
        if cfg is None:
            return {}
        tm = cfg.target_modules if cfg.target_modules is not None else cfg.target
        items = tm if isinstance(tm, (list, tuple)) else [tm]
        return {
            'target': [t.__name__ if isinstance(t, type) else str(t) for t in items],
            'include': list(cfg.include or []),
            'exclude': list(cfg.exclude or []),
            'module_exclude': [t.__name__ if isinstance(t, type) else str(t)
                               for t in (cfg.module_exclude or [])],
            'r': cfg.r, 'lora_alpha': cfg.lora_alpha,
            'gate': cfg.gate, 'dora': cfg.dora,
        }

    def state_payload(self):
        base: Dict[str, Any] = {}
        if self._lora_active:
            from codon.utils.lora import get_lora_state_dict
            base.update({
                'adapter': get_lora_state_dict(self._model),
                'lora_spec': self._lora_spec(),
            })
        else:
            base['model'] = self._model.state_dict()
        base['optimizers'] = {
            name: opt.state_dict() for name, opt in self._optimizers.items()}
        base['schedulers'] = {
            name: sched.state_dict() for name, sched in self._schedulers.items()}
        # Legacy single-optimizer keys (kept for older readers).
        base['optimizer'] = (
            self._optimizer.state_dict() if self._optimizer is not None else None)
        base['scheduler'] = (
            self._scheduler.state_dict() if self._scheduler is not None else None)
        if getattr(self._config, 'distributed_optimizer', False):
            from codon.pipeline.parallel import distributed_rank_world
            base['optimizer_world_size'] = distributed_rank_world()[1]
        return base

    def load_state_payload(self, payload):
        '''base.load_checkpoint() runs before setup(), so buffer here and restore after setup.'''
        self._pending_payload = payload
        if self._setup_done:
            self._apply_payload(payload)

    def _apply_payload(self, payload):
        adapter = payload.get('adapter')
        if adapter is not None:
            from codon.utils.lora import has_lora
            if not has_lora(self._model):
                raise RuntimeError(
                    'The checkpoint is a LoRA adapter but the model has no LoRA injected.'
                    'Set lora=LoRAConfig(enabled=True, ...) to match the saved config.')
            cur = self._model.state_dict()
            missing = [k for k in adapter if k not in cur]
            if missing:
                raise RuntimeError(
                    f'adapter does not match the current model, missing keys {missing[:6]}.'
                    f'keep the LoRA injection config consistent; saved spec={payload.get("lora_spec")}')
            self._model.load_state_dict(adapter, strict=False)
        elif payload.get('model') is not None:
            self._model.load_state_dict(payload['model'])
        optimizers = payload.get('optimizers')
        if optimizers is not None:
            for opt in self._optimizers.values():
                if hasattr(opt, 'sync_from_params'):
                    # refresh element shards from the just-loaded model weights
                    opt.sync_from_params()
            for name, state in optimizers.items():
                if name in self._optimizers and state is not None:
                    self._optimizers[name].load_state_dict(state)
        elif payload.get('optimizer') is not None and self._optimizer is not None:
            if hasattr(self._optimizer, 'sync_from_params'):
                self._optimizer.sync_from_params()
            self._optimizer.load_state_dict(payload['optimizer'])
        schedulers = payload.get('schedulers')
        if schedulers is not None:
            for name, state in schedulers.items():
                if name in self._schedulers and state is not None:
                    self._schedulers[name].load_state_dict(state)
        elif payload.get('scheduler') is not None and self._scheduler is not None:
            self._scheduler.load_state_dict(payload['scheduler'])

    def _checkpoint_rank_sharded(self) -> bool:
        '''With ZeRO-1 the optimizer state is rank-local, so each rank writes its own file.'''
        if not getattr(self._config, 'distributed_optimizer', False):
            return False
        from codon.pipeline.parallel import distributed_rank_world
        return distributed_rank_world()[1] > 1

    def _rank_checkpoint_path(self, path: str) -> str:
        from codon.pipeline.parallel import distributed_rank_world, rank_checkpoint_path
        rank, _ = distributed_rank_world()
        return rank_checkpoint_path(path, rank, self._checkpoint_rank_sharded())

    def _resolve_checkpoint_path(self, path: str) -> str:
        from codon.pipeline.parallel import distributed_rank_world, resolve_checkpoint_path
        rank, _ = distributed_rank_world()
        return resolve_checkpoint_path(
            path, rank, sharded=self._checkpoint_rank_sharded(),
            require_rank_file=self._checkpoint_rank_sharded())

    def _auto_resume_path(self) -> Optional[str]:
        from codon.pipeline.parallel import distributed_rank_world
        base = os.path.join(self._config.ckpt_dir, 'last.pt')
        if self._checkpoint_rank_sharded():
            # A non-sharded last.pt cannot restore a rank-local ZeRO optimizer state.
            rank, _ = distributed_rank_world()
            candidate = f'{base}.rank{rank}.pt'
            return candidate if os.path.exists(candidate) else None
        return base if os.path.exists(base) else None

    def save_checkpoint(self, path: str, wait: bool = True, **kwargs) -> str:
        '''Save a checkpoint, asynchronously when ``wait=False``.

        With ZeRO-1 each rank writes only its own optimizer shard to
        ``{path}.rank{rank}.pt`` in a background thread (callbacks already call the
        periodic path with ``wait=False``), so ranks never collide and training is
        not stalled by serialisation.
        '''
        return super().save_checkpoint(self._rank_checkpoint_path(path), wait=wait, **kwargs)

    def load_checkpoint(self, path: str, strict: bool = True) -> None:
        super().load_checkpoint(self._resolve_checkpoint_path(path), strict=strict)

    def train(
        self,
        dataset: Optional[List[Any]] = None,
        num_epochs: Optional[int] = None,
        steps_per_epoch: Optional[int] = None,
        batch_fn: Optional[Callable[[List[Any]], Iterator[Any]]] = None,
        use_amp: bool = False,
        eval_every_epochs: Optional[int] = None,
        eval_dataset: Optional[List[Any]] = None,
        resume_from: Optional[str] = None,
        prefetch_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        # without num_epochs, default to the sum of all stage epochs
        if num_epochs is None:
            num_epochs = sum(s.epochs for s in self._stages)
        if prefetch_batches is None:
            prefetch_batches = int(getattr(self, '_prefetch_batches', 0) or 0)

        # internalised checkpointing: auto-load last.pt when resume_from is absent
        if resume_from is None:
            auto = self._auto_resume_path()
            if auto is not None:
                resume_from = auto
                print(f'[*] Auto-resuming from {auto}')
            else:
                print(f'[*] No checkpoint at {self._config.ckpt_dir}/last.pt, starting from scratch.')

        return super().train(
            dataset if dataset is not None else self._stages,
            num_epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            batch_fn=batch_fn,
            use_amp=use_amp,
            eval_every_epochs=eval_every_epochs,
            eval_dataset=eval_dataset,
            resume_from=resume_from,
            prefetch_batches=prefetch_batches,
        )

    def save_stage(self, stage: SFTStage) -> None:
        '''Export weights at stage completion.
        LoRA mode is adapter-only by default (save_lora); with save_merged=True weights are merged and
        exported in full to stage.ckpt, then unmerged immediately so training continues uninterrupted.'''
        if self._lora_active:
            if self._lora_cfg.save_merged:
                self._model.merge_lora()
                try:
                    self._model.save_pretrained(stage.ckpt)
                finally:
                    self._model.unmerge_lora()
            else:
                self._model.save_lora(stage.ckpt)
        else:
            self._model.save_pretrained(stage.ckpt)

    def teardown(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
