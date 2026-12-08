from codon import *
from codon.config import field, configclass
from codon.pipeline.base import BasicPipeline, PipelinePhase, move_to_device
from codon.pipeline.callback import Callback
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput
from codon.block.engram import Engram
from codon.optim import build_adamw, Muon, RowSparseAdam
from codon.utils.plan import ContextTrainingPlanner, StatefulPlanRunner, Stage, TrainingPlan

import math
import inspect

from tqdm import tqdm


# =========================================================================
# 一、配置（替代 build_config）
# =========================================================================

@configclass
class PretrainConfig:
    # ---- 模型 ----
    compiled: bool = field(default=True)
    # 把「前向 + CE/aux loss + 反向」整体交给 torch.compile（默认关）。
    # 与 compiled 二选一即可：compile_step 覆盖范围更大、首次编译更便宜
    # （8 层 MotifA1 上 2.8 s vs 14.9 s），实测 fwd+bwd 1.23× / 整步 1.79×。
    compile_step: bool = field(default=False)
    # torch.compile 的 mode：'default' | 'reduce-overhead' | 'max-autotune'。
    # 'reduce-overhead' 用 CUDA Graph 摊掉 launch 开销，对 dispatch 受限的栈
    # （HyperStack：一步约 2 万个 kernel）收益最大——实测 8 层 MotifA1 1.2×，
    # 2 块 HyperStack（340.9M）L=512 的整步 270→85 ms（3.2×）。
    # 但它与 GQA 的 flash-attn 反向在本机 8 GB 上组合会 CUDA 崩溃（dense 模型），
    # 因此默认仍是 'default'，需要时由调用方显式打开。
    compile_mode: str = field(default='default')

    # ---- 数据拆包（多模态用）----
    # None = 默认纯文本拆包：batch -> ({'input_ids': inputs}, labels)
    # 自定义签名：batch_builder(batch) -> (model_kwargs: dict, labels: Tensor)
    # 例如 VLM：lambda b: ({'input_ids': b[1], 'images': b[3],
    #                      'image_patch_id': PATCH_ID}, b[2])
    batch_builder: Optional[Callable] = field(default=None)

    # ---- 分段上下文计划 ----
    # 渐进式上下文（Foundation -> Expansion_* -> Stabilization）默认关闭：
    # 关闭时直接按 target_context 单阶段训练；需要旧行为时显式设为 True。
    progressive_context: bool = field(default=False)
    base_context: int = field(default=512)
    target_context: int = field(default=4096)
    global_batch_tokens: int = field(default=8192 * 2)
    step_mode: str = field(default='recommended')   # 'min' | 'recommended' | 'overfit'

    # ---- 优化器 ----
    learning_rate: float = field(default=3e-4)
    weight_decay: float = field(default=0.1)
    beta1: float = field(default=0.9)
    beta2: float = field(default=0.95)
    eps: float = field(default=1e-8)
    grad_clip_norm: float = field(default=1.0)
    min_lr_ratio: float = field(default=0.1)
    warmup_steps: Optional[int] = field(default=None)
    # AdamW 用 CUDA 融合实现（multi-tensor，单步 2.8×；显存略增）。
    # None = 自动（参数全在 CUDA 上时开启，失败回退）。
    optimizer_fused: Optional[bool] = field(default=None)

    # ---- Engram 参数组（论文：表用 Adam、5× LR、weight decay 0）----
    # 检测模型里的 Engram 模块，把 tables 拆成独立 RowSparseAdam；
    # 表不进全局梯度裁剪（稀疏、且裁剪会把 1e-3 量级的梯度 norm 压坏）。
    enable_engram_optimizer: bool = field(default=True)
    engram_lr_multiplier: float = field(default=5.0)
    engram_weight_decay: float = field(default=0.0)
    engram_clip_norm: Optional[float] = field(default=None)
    # 表优化器的 LR 调度：'cosine' 与 backbone 共用 warmup+cosine；
    # 'constant' 只 warmup、之后保持 5× 基础 LR（论文里表通常不退火）。
    engram_lr_schedule: str = field(default='cosine')
    # 自动从 EOS 推导 document_ids 传给 Engram（避免 packed 序列的 N-gram
    # 跨文档）；自定义 batch_builder 已带 document_ids 时不覆盖。
    derive_engram_doc_ids: bool = field(default=True)
    # DDP/分片：表梯度在 backward 里已经跨 rank 求和，而 DDP 会把 dense
    # 梯度取平均 —— 为了让两者语义一致，这里把已求和的表梯度乘 1/world。
    # 如果你手动对 dense 梯度做 SUM all_reduce（不是 DDP 平均），设为 False。
    ddp_table_grad_scaling: bool = field(default=True)

    # 分片 checkpoint：每个 rank 只写自己的表分片（避免 rank0 gather 全表）；
    # 各 rank 必须写到不同路径/目录，否则会互相覆盖。
    sharded_checkpoint: bool = field(default=False)

    # ---- Muon（backbone 的 2D/4D 权重；embedding/1D/norm 仍用 AdamW）----
    use_muon: bool = field(default=False)
    muon_momentum: float = field(default=0.95)
    muon_lr_multiplier: float = field(default=1.0)
    muon_ns_steps: int = field(default=5)

    # ---- checkpoint（内化）----
    ckpt_dir: str = field(default='./ckpt')
    save_every_steps: int = field(default=2000)
    keep_last: int = field(default=3)

    # ---- 进度条 ----
    use_progress: bool = field(default=True)

    # ---- sanity check（prompt 前缀列表）----
    sanity_prompts: List[str] = field(default_factory=lambda: ['The'])
    sanity_every_steps: int = field(default=2000)
    sanity_max_new_tokens: int = field(default=50)


def cal_warmup(total_steps: int) -> int:
    if total_steps >= 20000:
        return max(2000, min(10000, int(total_steps * 0.05)))
    return max(1, int(total_steps * 0.08))


# =========================================================================
# 二、自实现学习率调度器（替代 build_optim_and_scheduler 里的 scheduler）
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
# 三、内置回调：进度条 / 自动 checkpoint / sanity check
# =========================================================================

class _ProgressBar(Callback):
    '''挂在基类 on_step_end 上的 tqdm 进度条。'''

    def __init__(self, pipeline, num_epochs=1):
        self.pipeline = pipeline
        self.num_epochs = num_epochs
        self.pbar = None

    def on_train_start(self, pipeline):
        total = pipeline.total_steps * max(1, self.num_epochs)
        self.pbar = tqdm(
            total=total,
            initial=pipeline.state.global_step,   # 续训后从恢复的步数继续
            desc='Pretraining',
            dynamic_ncols=True,
        )

    def on_step_end(self, pipeline, step_metrics):
        if self.pbar is None:
            return
        self.pbar.set_postfix({
            'Loss': f"{step_metrics.get('loss/train', 0.0):.4f}",
            'LR':   f"{step_metrics.get('lr', 0.0):.2e}",
            'Seq':  int(step_metrics.get('seq_len', 0)),
        })
        self.pbar.update(1)

    def on_train_end(self, pipeline):
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None


class _AutoCheckpoint(Callback):
    '''周期 last.pt + 正常 final.pt + 中断/异常紧急保存。'''

    def __init__(self, pipeline, directory, every_steps, keep_last=3):
        self.pipeline = pipeline
        self.dir = directory
        self.every = every_steps
        self.keep = keep_last
        self._ckpts: List[str] = []
        os.makedirs(directory, exist_ok=True)

    def _save(self, tag):
        path = os.path.join(self.dir, f'{tag}.pt')
        self.pipeline.save_checkpoint(path)       # 基类原子写
        tqdm.write(f'[*] Checkpoint saved to {path}')
        # 仅对编号型（非 last/interrupted/emergency）做 keep_last 清理
        if tag not in ('last', 'interrupted', 'emergency'):
            self._ckpts.append(path)
            while len(self._ckpts) > self.keep:
                victim = self._ckpts.pop(0)
                try:
                    os.remove(victim)
                except OSError:
                    pass

    def on_step_end(self, pipeline, metrics):
        if self.every and pipeline.state.global_step % self.every == 0:
            self._save('last')

    def on_interrupt(self, pipeline):             # Ctrl+C / SIGINT（基类已捕获）
        self._save('interrupted')
        self._save('last')

    def on_train_end(self, pipeline):
        # 基类 finally 里必调 on_train_end：
        #   phase==FINISHED → 正常结束；否则是异常退出 → 紧急保存
        if pipeline.state.phase == PipelinePhase.FINISHED:
            self._save('final')
            self._save('last')
        else:
            tqdm.write('[!] Training ended abnormally — saving emergency checkpoint')
            self._save('emergency')
            self._save('last')


class _SanityCheck(Callback):
    '''按 sanity_prompts 列表逐个跑 run_sanity_check。'''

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
        self._run()                               # 训练开始先跑一轮（含续训后）

    def on_step_end(self, pipeline, metrics):
        if self.every and pipeline.state.global_step % self.every == 0:
            self._run()


# =========================================================================
# 四、Pipeline 本体
# =========================================================================

class PretrainPipeline(BasicPipeline):
    def __init__(self, model, tokenizer, config, device=None, callbacks=None, seed=None):
        device = model.device if not device else device
        super().__init__(device, callbacks, seed)
        self.callbacks = list(self.callbacks)     # 拷贝，避免污染调用方传入的列表

        self._model = model
        self._model_compiled: Optional[CausalLanguageModel] = (
            torch.compile(self._model, dynamic=True,
                          mode=getattr(config, 'compile_mode', 'default'))
            if config.compiled else None
        )
        self._tokenizer = tokenizer
        self._config = config
        self._eos_id = tokenizer.fast_tokenizer.eos_token_id

        # ---- 延迟构建（setup / iterate_epochs 里填充）----
        self._plan = None
        self._total_steps = 0
        self._optimizers: Dict[str, torch.optim.Optimizer] = {}
        self._schedulers: Dict[str, torch.optim.lr_scheduler.LRScheduler] = {}
        self._optimizer = None    # 'backbone' 的别名，兼容旧调用
        self._scheduler = None    # 'backbone' 的别名，兼容旧调用
        self._engram_table_ids: set = set()
        self._dataset = None
        self._runner = None
        self._step_fn = None
        self._accepts_doc_ids: Optional[bool] = None

        # ---- 续训：base 的 load_checkpoint 在 setup() 前调用，先缓存 ----
        self._pending_payload: Optional[Dict[str, Any]] = None
        self._pending_runner_state: Optional[Dict[str, Any]] = None

        # ---- 注入内置回调 ----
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

    # ------------------------------------------------------------ 属性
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
        '''模型里所有 Engram 模块（name, module），按名字排序保证确定性。'''
        return sorted(
            ((name, mod) for name, mod in self._model.named_modules()
             if isinstance(mod, Engram)),
            key=lambda item: item[0],
        )

    # ------------------------------------------------------------ setup
    def setup(self):
        self._model = self._model.to(self.device)

        self._plan = self._build_plan()
        self._total_steps = self._plan.total_steps
        self._plan.print_report()

        self._build_optimizer_and_scheduler()

        # 续训载荷：optimizer/scheduler 已就绪，现在真正恢复
        if self._pending_payload is not None:
            self._apply_payload(self._pending_payload)
            self._pending_payload = None

        # 进程级兜底保存（SIGTERM / kill / 崩溃后的 atexit）
        try:
            from codon.utils.lifecycle import exit_manager
            exit_manager.register(self._exit_safety_save)
        except Exception:
            pass

    def _build_plan(self) -> TrainingPlan:
        '''构建训练计划。

        `progressive_context=False`（默认）时，把三段式计划折叠成
        target_context 的单阶段计划；`True` 时才启用 Foundation ->
        Expansion_* -> Stabilization 的渐进式上下文。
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

        # 固定上下文：预算沿用 planner 的 total_tokens，batch/chunk 按
        # target_context 重新计算（seq_len+1 是 ChunkedTokenStream 的跨度）。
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
            # RowSparseAdam 需要稀疏 COO 梯度；直接改模块配置，避免调用方
            # 还要记得给每个 Engram 传 sparse_grad=True。
            for _, module in engrams:
                module.config.sparse_grad = True
            # RowSparseAdam 只按命中的行更新，避免 5.7B 表的稠密梯度/Adam 状态。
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
                # 只做线性 warmup，之后保持 5× 基础 LR（不退火）。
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
        # 兼容旧代码：_optimizer/_scheduler 指向 backbone。
        self._optimizer = optimizers['backbone']
        self._scheduler = self._schedulers['backbone']

    # ------------------------------------------------------------ 数据 / epoch
    def _ensure_runner(self, dataset):
        if self._runner is not None and self._dataset is dataset:
            return
        self._dataset = dataset
        self._runner = StatefulPlanRunner(self._plan, dataset, self._eos_id)
        if self._pending_runner_state is not None:
            self._runner.load_state_dict(self._pending_runner_state)
            self._pending_runner_state = None

    def iterate_epochs(self, dataset):
        '''一个 "epoch" == 跑完整张计划（默认单阶段 Fixed；progressive_context=True 时 Foundation -> Expansion_* -> Stabilization）。'''
        self._ensure_runner(dataset)
        while True:
            yield self._runner
            self._runner = StatefulPlanRunner(self._plan, self._dataset, self._eos_id)

    # ------------------------------------------------------------ 单步训练
    @staticmethod
    def _default_batch_builder(batch):
        '''默认拆包：`(stage, inputs, labels)` -> `({'input_ids': inputs}, labels)`。'''
        if len(batch) == 3:
            _, inputs, labels = batch
        else:
            inputs, labels = batch
        return {'input_ids': inputs}, labels

    def _unpack_batch(self, batch):
        '''按 `batch_builder` 把一条 batch 拆成 `(模型 kwargs, labels)`。

        默认实现兼容纯文本的 `(stage, inputs, labels)`；多模态（图像 + 占位符索引）
        只需传入自定义 `batch_builder`，无需改训练循环。
        '''
        builder = getattr(self._config, 'batch_builder', None)
        if builder is None:
            return self._default_batch_builder(batch)
        return builder(batch)

    @staticmethod
    def _to_device(value, device):
        '''递归把 kwargs 里的张量搬到 device（见 `codon.pipeline.base.move_to_device`）。

        多模态的 `images` 既可能是扁平的图像列表，也可能是「每 batch 行一个子列表」，
        压平会丢掉 batch 归属，因此这里逐层重建容器而不是 flatten。
        '''
        return move_to_device(value, device)

    def _fwd_loss_bwd(self, model_kwargs, labels):
        '''前向 + CE/aux loss + 反向；`compile_step` 打开时整个函数会被编译。'''
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            output: CausalLanguageModelOutput = self.model(**model_kwargs)
            loss = F.cross_entropy(output.logits.view(-1, output.logits.size(-1)), labels.view(-1))
            if output.aux_loss is not None:
                loss = loss + output.aux_loss
        loss.backward()
        return loss

    def _get_step_fn(self):
        '''懒构建（首次 `train_step` 时才编译，避免 setup 阶段白等）。'''
        if getattr(self, '_step_fn', None) is None:
            if getattr(self._config, 'compile_step', False):
                self._step_fn = torch.compile(
                    self._fwd_loss_bwd, dynamic=False,
                    mode=getattr(self._config, 'compile_mode', 'default'))
            else:
                self._step_fn = self._fwd_loss_bwd
        return self._step_fn

    def _model_accepts_document_ids(self) -> bool:
        '''模型 forward 是否接受 `document_ids`（Engram 的文档边界）。'''
        if self._accepts_doc_ids is None:
            try:
                params = inspect.signature(self._model.forward).parameters
            except (TypeError, ValueError):
                params = {}
            self._accepts_doc_ids = 'document_ids' in params
        return self._accepts_doc_ids

    @staticmethod
    def _derive_document_ids(input_ids, eos_id):
        '''从 EOS 位置推导文档段 id。

        EOS 归属前一段，EOS 之后的第一个 token 开启新段；这样段首位置会
        重置 Engram 的 N-gram 窗口，避免跨文档取词。
        '''
        is_eos = (input_ids == eos_id).to(torch.int64)
        return is_eos.cumsum(dim=-1) - is_eos

    def _add_document_ids(self, model_kwargs):
        '''给带 Engram 的模型补 `document_ids`（仅当 forward 支持）。'''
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
        model_kwargs = {k: self._to_device(v, self.device) for k, v in model_kwargs.items()}
        labels = labels.to(self.device)

        for optimizer in self._optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        loss = self._get_step_fn()(model_kwargs, labels)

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
            'loss/train': float(loss.detach().float()),
            'lr': self.current_lr,
            # batch 首元素是 stage 时取计划里的 seq_len；自定义 batch_builder 可能不带 stage
            'seq_len': float(getattr(batch[0], 'seq_len', labels.shape[-1])),
        }

    def _scale_sharded_table_grads(self):
        '''让分片表梯度与 DDP 的 dense 梯度平均语义一致。'''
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
        '''可选：单独裁剪表梯度（默认不做，只在显式配置时启用）。

        稀疏 COO 梯度不能直接交给 ``clip_grad_norm_``，这里按 ``_values()``
        的范数缩放；稠密表梯度走标准路径。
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
        sharded = self._config.sharded_checkpoint and any(
            module.is_sharded for _, module in modules
        )
        if sharded:
            # 每个 rank 只序列化自己的表分片，不做 rank0 gather。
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
            # 表本体单独存：默认分片时 rank0 保存全表；sharded_checkpoint
            # 打开时改为每个 rank 各存各的 engram_shards。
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
        '''base.load_checkpoint() 在 setup() 前调用，先缓存、setup 后真正恢复。'''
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
                # 表的形状随分片（world_size）变化，不能直接 load_state_dict；
                # 其余参数照常加载，表稍后从 engram metadata/shard 恢复。
                prefixes = tuple(f'{name}.tables' for name in table_names)
                state = {
                    key: value for key, value in state.items()
                    if not key.startswith(prefixes)
                }
            self._model.load_state_dict(state, strict=False)
            self._restore_engram_tables(engram_metas, engram_shards)

        optimizers = payload.get('optimizers')
        if optimizers is not None:
            for name, state in optimizers.items():
                if name in self._optimizers:
                    self._optimizers[name].load_state_dict(state)
        elif payload.get('optimizer') is not None and self._optimizer is not None:
            # 旧版 checkpoint（单优化器）。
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
        '''从 checkpoint 恢复（分片）表。

        单进程：metadata 里有 rank0 保存的全表，直接 ``import_tables``。
        多进程分片：默认只有 rank0 的 metadata 带全表，rank0 把全表 broadcast，
        各 rank 再切自己的分片，因此 checkpoint 与 world_size 无关。
        ``sharded_checkpoint`` 打开时每个 rank 各自保存了本地分片，直接
        ``load_checkpoint_shard``（要求 world size 一致）。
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
        '''为分片保存/加载做准备：让每个 rank 的表内容一致（无 dist 时不动）。

        默认 checkpoint 由 rank0 写全表；若各 rank 的表在训练中被不同步地
        加载/更新，这里用 rank0 的副本覆盖全组。单进程直接 export/import 一次，
        用于验证取表路径可用。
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

    def save_checkpoint(self, path: str) -> None:
        '''保存 checkpoint；分片时文件名追加 ``.rank{rank}`` 避免互相覆盖。

        ``sharded_checkpoint`` 路径不做任何 gather：每个 rank 只序列化自己的
        表分片；默认路径仍由 ``checkpoint_meta()`` 在 rank0 汇成全表。
        '''
        if self._config.sharded_checkpoint:
            try:
                import torch.distributed as dist
                if dist.is_available() and dist.is_initialized():
                    path = f'{path}.rank{dist.get_rank()}.pt'
            except ImportError:
                pass
        super().save_checkpoint(path)

    def load_checkpoint(self, path: str, strict: bool = True) -> None:
        super().load_checkpoint(path, strict=strict)
        self._sync_engram_tables()

    # ------------------------------------------------------------ train（自动续训）
    def train(
        self,
        dataset: List[Any],
        num_epochs: int = 1,
        steps_per_epoch: Optional[int] = None,
        batch_fn: Optional[Callable[[List[Any]], Iterator[Any]]] = None,
        grad_accum_steps: int = 1,
        use_amp: bool = False,
        max_grad_norm: Optional[float] = None,
        eval_every_epochs: Optional[int] = None,
        eval_dataset: Optional[List[Any]] = None,
        resume_from: Optional[str] = None,
    ) -> Dict[str, float]:
        # ---- checkpoint 内化：不传 resume_from 时自动加载 last.pt ----
        if resume_from is None:
            auto = os.path.join(self._config.ckpt_dir, 'last.pt')
            if os.path.exists(auto):
                resume_from = auto
                print(f'[*] Auto-resuming from {auto}')
            else:
                print(f'[*] No checkpoint at {auto}, starting from scratch.')

        if self._progress_cb is not None:
            self._progress_cb.num_epochs = num_epochs

        return super().train(
            dataset,
            num_epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            batch_fn=batch_fn,
            grad_accum_steps=grad_accum_steps,
            use_amp=use_amp,
            max_grad_norm=max_grad_norm,
            eval_every_epochs=eval_every_epochs,
            eval_dataset=eval_dataset,
            resume_from=resume_from,
        )

    # ------------------------------------------------------------ 兜底保存
    def _exit_safety_save(self):
        '''exit_manager 兜底：进程退出（含 SIGTERM/崩溃）时再存一次 last.pt。'''
        try:
            if self._optimizer is not None:
                path = os.path.join(self._config.ckpt_dir, 'last.pt')
                self.save_checkpoint(path)
                print(f'[*] Exit safety checkpoint saved to {path}')
        except Exception as e:
            print(f'[!] Exit safety save failed: {e}')

    # ------------------------------------------------------------ 评估 / 清理
    def evaluate(self, dataset=None):
        if dataset is None:
            return {}
        self._model.eval()
        total, n = 0.0, 0
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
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
        self._model.train()
        return {'loss/eval': total / max(n, 1)}

    def teardown(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()