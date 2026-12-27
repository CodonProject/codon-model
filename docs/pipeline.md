# Training Pipelines Documentation

多模态（图片 / 音频）接入 `codon.pipeline.pretrain` 与 `codon.pipeline.sft` 的约定。
占位符语义见 [Session](utils/session.md)，模型侧契约见 `codon/motif/chord/model.py`
与 [Media](utils/media.md)。

---

## Pretrain

```python
@configclass
class PretrainConfig(CompileMixin, CheckpointMixin, OptimizerMixin):
    compiled: bool = True
    batch_builder: Optional[Callable] = None     # batch -> (model_kwargs, labels)
    ...
```

共用字段放在 `codon.pipeline.config` 的 mixin 里，字段名和默认值保持平铺在各自配置上：

* `CompileMixin`（Pretrain / SFT）：`compile_step`、`compile_mode`、`gradient_checkpointing`、
  `ce_chunk_size`、`fused_linear_ce`、`prefetch_batches`；
* `CheckpointMixin`（Pretrain / SFT）：`save_every_steps`、`keep_last`、`stream_shards`；
* `OptimizerMixin`（Pretrain / SFT / DPO / GRPO）：`distributed_optimizer`、`optimizer_fused`；
* `RLCompileMixin`（DPO / GRPO）：`compile_ref`、`use_gradient_checkpointing`、`disable_dropout`。

`compiled`、`learning_rate`、`weight_decay`、`ckpt_dir` 等各 pipeline 默认值不同的字段
仍由子类自己声明。

`train_step` 的流程：

```python
model_kwargs, labels = self._unpack_batch(batch)          # 默认: ({'input_ids': inputs}, labels)
model_kwargs = {k: move_to_device(v, self.device) for k, v in model_kwargs.items()}
output = self.model(**model_kwargs)
loss = F.cross_entropy(output.logits.view(-1, V), labels.view(-1))   # ignore_index=-100
```

* `batch_builder` 是**显式契约**：想喂什么就返回什么，训练循环原样 `**` 展开；
* `move_to_device` 递归搬张量，保留「每 batch 行一个子列表」的嵌套结构；
* 模态位置在 `labels` 里写 `-100`（`Session.to_tensors()` 已经把占位符 mask 掉）。

多模态 batch 示例：

```python
cfg = PretrainConfig(
    compiled=False,                                     # 见文末注意事项
    batch_builder=lambda b: (
        {'input_ids': b['input_ids'],                   # 含 <|modality_image_pad|>
         'images': b['images'],                         # 扁平 list 或 [[img], [img]]
         'image_patch_indices': b['image_patch_indices'],  # 也可以只给 'image_patch_id'
         'mask': b['attention_mask'],
         'audios': b['audios'],
         'audio_patch_indices': b['audio_patch_indices']},
        b['labels'],
    ),
)
pipe = PretrainPipeline(model, tokenizer=tokenizer, config=cfg)
```

数据侧：`ChunkedTokenStream` 只产出纯文本 `(inputs, labels)`，多模态需要自带 stream。
TinyCorpus 会被 `TextFileDataset` / `FlatDataset` 自动检测并在读取时清洗（HTML 实体、英文去分词、中文空格与破折号），因此 WMT 子集无需再排除。通用的按字段排除（`exclude={'source': 'books'}`）同样在进入 stream 前生效，`PretrainPipeline.train(dataset, ...)` 的
`dataset` 已经完成过滤，stream 与管线无需额外分支；`start/pretrain.py` 可通过 repeatable
`--exclude FIELD=VALUE` 传入额外的过滤规则。
（自定义 stream 并组装进 `PretrainPipeline`；pipeline 本身不假设输入形态）。

### 上下文计划（默认固定上下文）

`PretrainPipeline` 默认 `progressive_context=False`：按 `target_context` 单阶段
训练（计划里只有一个 `Fixed` stage）。旧版的渐进式上下文
`Foundation -> Expansion_* -> Stabilization` 需要显式开启：

```python
cfg = PretrainConfig(
    progressive_context=True,   # 默认 False
    base_context=512,           # 仅渐进式生效
    target_context=4096,
)
```

两种模式的 token 预算都由 `ContextTrainingPlanner` 计算，区别只在是否把预算
拆到多个上下文长度上；单阶段模式仍可用 `global_batch_tokens` 控制词元/步。

### Engram

模型含 Engram 且 `forward` 接受 `document_ids` 时（如 `MotifA1`），
`PretrainPipeline` 默认（`derive_engram_doc_ids=True`）按 EOS 为每个 packed
文档推导段 id 并传进模型，使 Engram 的 N-gram 在文档起点重置，不会跨文档
取词；自定义 `batch_builder` 显式给出的 `document_ids` 优先。

`engram_lr_schedule='constant'` 让 5× 表 LR 在 warmup 后保持恒定；默认
`'cosine'` 与 backbone 一起退火。

---

## SFT

`SFTPipeline.train_step` 按 **forward 签名**从 batch dict 里挑字段：

| batch 字段 | forward 形参 | 说明 |
|-----------|-------------|------|
| `input_ids` | `input_ids` | 必填 |
| `images` / `image_patch_indices` / `image_patch_id` | 同名 | 多模态占位符注入 |
| `audios` / `audio_patch_indices` / `audio_patch_id` | 同名 | 同上（mel） |
| `attention_mask` | `mask` | 0/1 右填充掩码，[B, L] 会被展开成 [B, 1, 1, L] |

纯文本模型（`forward` 不收这些形参）只会拿到 `input_ids`，不会被多模态字段弄出 `TypeError`
（`codon.pipeline.base.select_model_kwargs`）。

**占位符参数按模型推导**：`SFTPipeline` 在构建 stage 时读取
`image_patch_size` / `audio_pool_stride`（`MotifChord` = 16 / 8）并注入数据集；
`CodonSFT` / `MotifSFT` 都接受 `patch_size` / `audio_pool_stride`（自定义数据集没有这两个
形参时会自动跳过）。也可以显式覆盖：

```python
cfg = SFTConfig(
    stage_specs=[{'name': 's0', 'folder': './data', 'epochs': 1, 'ckpt': './s0'}],
    dataset_kwargs={'patch_size': 16, 'audio_pool_stride': 8},   # 显式值优先
    lora=None,                                                   # 见文末注意事项
)
pipe = SFTPipeline(model, tokenizer=tokenizer, config=cfg)
```

### 关于 padding

SFT 数据集把 batch 右填充到 `pad_length`，这对 chord 是安全的：因果注意力与线性（GDN）
递归都只向后传播，padding 在末尾不会影响真实 token 的位置；同时 `labels` 在 padding 处是
`-100`，GQA 层的 padding key 也会被 `mask` 屏蔽（GDN 层本来就不消费 `attention_mask`）。
左填充或 pack 序列请自行保证语义。

---

## 训练步加速

几个开关在 `PretrainConfig` / `SFTConfig` 上，默认全部关闭（`optimizer_fused=None` 时按可用性自动选）。

```python
cfg = PretrainConfig(
    optimizer_fused=True,      # 融合 AdamW（CUDA 上默认自动开启）
    compile_step=True,         # 只编译 fwd + loss + backward 这一段
    grad_accum_steps=1,        # 梯度累积微批数（见下文）
)
sft_cfg = SFTConfig(
    optimizer_fused=True,      # 同上，走同一个 build_adamw
    compile_step=True,         # shift-CE + aux_loss + backward 一段编译
)
```

`codon.optim.build_adamw` 是这两条路径共用的构造器：

```python
build_adamw(params, *, lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
            weight_decay=0.1, fused: bool | None = None) -> torch.optim.AdamW
```

* `fused=None`：参数全在 CUDA 上才尝试 `fused=True`，失败时静默回退到默认实现；
  显式传 `True` 则失败直接抛错（避免「以为开了融合」）；
* 接受参数组 list（`PretrainPipeline` 用它把 norm / bias 的 weight decay 设 0）。

`compile_step=True` 时 `train_step` 里的前向 + loss + `backward` 被 `torch.compile`
包成一个函数（`dynamic=False`），`clip_grad_norm_`、`optimizer.step`、`scheduler.step`
留在图外——它们本来就是单 kernel / 纯 Python。`PretrainPipeline` 编译的是
`_fwd_loss_bwd`，`SFTPipeline` 是 `_fwd_loss_bwd`（shift-CE + `aux_loss`），两者共用
`compile_mode` 语义。

实测（RTX 5070 Laptop 8 GB，`MotifA1` 8 层 55.9M，bf16 autocast，B=1，L=1024）：

| 配置 | opt.step（单独） | 整步 median | 整步 best | 峰值显存 |
|------|-----------------|------------|----------|---------|
| 默认 AdamW（foreach） | 17.5 ms | 67.8 ms | 51.0 ms | 1340 MB |
| `optimizer_fused=True` | **6.3 ms** | 49.5 ms | 44.1 ms | 1348 MB |
| 再加 `compile_step=True` | — | **31.6 ms** | **31.1 ms** | 1195 MB |

即融合优化器约 1.4×、再加行内编译约 2.1×（按 best 口径 1.16× / 1.64×；本机时钟抖动大，
建议看同进程交替测量的 median）。编译成本：`compile_step` 约 2.8 s/形状；
`compiled=True`（整个 `model` 包一层 graph）是 1.21×、编译 ~15 s；把整个 step
（含优化器）一起编译能到 1.79× 但要 75 s，且换形状就重编，所以默认只给到函数级。

`SFTPipeline` 用同一套原语：A1 8 层、B=2、L=1024、bf16 实测 eager 93.2 ms/step，
`SFTConfig(compile_step=True)`（含 CUDA 上自动开启的融合 AdamW）**54.6 ms/step ≈ 1.7×**。
LoRA 只训 adapter 时收益主要来自冻结塔前向，`compile_step` 提升有限；梯度裁剪也只作用
在可训练参数上（不再遍历冻结塔）。

### 梯度累积

`grad_accum_steps`（`PretrainConfig` / `SFTConfig`，默认 1）在 `train_step` 内按 batch 维
把一步 batch 切成 N 个微批：每个微批只 `backward`，所有微批结束后才做梯度裁剪 +
`optimizer.step()` + `scheduler.step()`（优化器只 step 一次）。返回的 `loss/train` 按
token 数加权平均，和等价大 batch 的口径一致；分片 Engram 表的 DDP 梯度缩放也在全部
反向之后、step 之前执行。

每个微批的 CE 是「本微批 token 均值」，所以反向时按 `本微批有效 token 数 / 整批有效
token 数` 缩放（`_fwd_loss_bwd(..., loss_scale)`），这样累加出来的梯度等于一次性大
batch 的梯度。注意：有效 batch 仍是 `global_batch_tokens`（切分现有 batch，不会变大）；
要增大有效 batch，请同时调大 `global_batch_tokens` 与 `grad_accum_steps`。

```python
cfg = PretrainConfig(global_batch_tokens=32768, grad_accum_steps=4)  # 4 个微批 = 1 个 step
```

验证：`test/test_pipeline_optimizations.py` 的
`test_pretrain_grad_accum_gradients_match_full_batch` /
`test_sft_grad_accum_gradients_match_full_batch` 在关闭 autocast 后逐参数比较 `.grad`，
累积梯度与一次性大 batch 一致到 `atol=1e-6 / rtol=1e-5`。端到端对照（`dev/_loss_curve.py`
+ `dev/_loss_report.py`，300 步真实训练）：修复后累积曲线与整批曲线的 max|Δloss|=0.002
（bf16 噪声量级），未缩放的旧行为偏差 0.022（≈10×），见 `dev/_loss_out/report.md`。

### 高效训练补充项

- **梯度检查点**：`PretrainConfig.gradient_checkpointing` / `SFTConfig.gradient_checkpointing`
  （默认 `False`）调用 `set_checkpoint(True)`，对解码器层做
  `torch.utils.checkpoint(..., use_reentrant=False)` 重算；`eval()` 或参考模型分支不重算
  （`set_checkpoint(False)`）。
- **分块交叉熵**：`ce_chunk_size > 0` 走 `chunked_cross_entropy`（只保留 token 分块的
  softmax 中间量，梯度照常回传）；默认 `0` 时 SFT 用
  `F.cross_entropy(logits[:, :-1, :].transpose(1, 2), labels[:, 1:])` 的 3-D 视图，
  避免把 `[B*T, V]` 整块复制。**Fused linear CE**：`PretrainConfig.fused_linear_ce` /
  `SFTConfig.fused_linear_ce`（`None` = 自动：CUDA 且模型支持时开启；`True/False` 强制）。
  开启后模型 forward 传 `return_last_hidden=True`，跳过 LM-head 投影并返回
  `CausalLanguageModelOutput.last_hidden_state`，管线用
  `fused_linear_cross_entropy(hidden, proj_out.weight, labels, bias, chunk_size, shift)`。
  CUDA 上半精度 hidden（或 autocast 下 fp32 head 权重）且安装了 Triton 时，forward 走
  流式 Triton kernel：按 `[BLOCK_M, BLOCK_V]` tile 遍历词表并在线累加 log-sum-exp，
  全程不物化 `[tokens, vocab]` logits，`ignore_index=-100` 行不计入分母；
  backward 按 `chunk_size` 重算 logits 并分块累加 fp32 的权重梯度。CPU、fp32 或无 Triton
  时回退到逐 token 块 linear+CE。`MotifA1` / `MotifA2` / `MotifChord` 均已支持；
  `MotifA2` 的 MoE 路由 dropout 仍在训练模式生效。实测 head `dim=768 / vocab=16064`：
  Triton 前向不落 logits 显存；backward `chunk_size=512` 约快于 2048（8 GB GPU），
  峰值显存约为非 fused 分块路径的 60%。
  `PretrainPipeline.evaluate()` 同样走 fused 路径或按 `self._ce_chunk_size`
  分块（`None` 时按 logits 大小自动解析），多卡评估按 rank 切分样本列表，并在设备上
  累加总损失、末尾只同步一次。
- **`compile_mode='auto'`**：CUDA 上且模型栈含 HyperStack、不含 GQA 类时选
  `reduce-overhead`（CUDA Graphs 对 dispatch 受限深栈最有用），其余保持 `default`
  （dense GQA 的 attention backward 在 CUDA Graph 下不稳）。
- **数据预取**：`prefetch_batches`（Pretrain/SFT 的 `train()` 参数或
  config 字段，>0 开启）用后台线程按该深度预取 batch；CUDA 下将 CPU batch 固定内存并
  以 `non_blocking=True` 异步 H2D。默认 0 保持同步内联循环。
- **异步 checkpoint**：`BasicPipeline.save_checkpoint(path, wait=False)` 先做 CPU 快照，
  再由后台线程写文件；`wait_checkpoint()` 等待并抛出后台错误。`AutoCheckpoint`
  的周期 `last.pt` 保存默认异步，`final` / `interrupted` / `emergency` 仍同步。
  `stream_shards=True`（`BasicPipeline.save_checkpoint` 参数，或
  `PretrainConfig` / `SFTConfig` 的 `stream_shards` 字段，经 `AutoCheckpoint` 透传）
  改为**目录式流式分片 checkpoint**：payload 扁平化为张量引用后按 `shard_bytes`
  （默认 64 MiB）分组，快照只在调用线程逐组进行，后台线程每次只持有一组 CPU 张量
  写 `shard-*.pt`，最后原子写出 `meta.pt`；加载时按 meta 恢复嵌套结构并重整为张量。
  同一路径重复保存会清理旧 generation 的分片；`keep_last` 清理支持目录。默认
  `stream_shards=False` 仍是原来的单文件格式。
- **指标同步开销**：`MetricsTracker.log` 接受 0 维/单元素张量并以 detached 设备张量
  存储，不在每步 `.item()`；`last()/get()/snapshot()` 按需物化，`snapshot()` 把所有
  指标的窗口均值堆叠后只做一次 `.cpu()`。Pretrain/SFT 的 `train_step` 返回设备张量
  损失；`ProgressBar` 在 `on_step_end` 只每 10 步同步一次 loss 并缓存显示。
- **RL 步内优化**：GRPO 一个组的 G 条 completion 合并为一次批量 `model.generate`；
  首个内层迭代的 `new_lp.detach()` 兼作 `old_logprobs`（`num_iterations=1` 时不再额外
  跑一次 no-grad 前向）；GRPO/DPO 的 padding batch 先在 CPU 构造再整块搬运，指标归约合并为
  一次同步。
- **优化器微优化**：`build_adamw` 的 CUDA 非融合回退优先 `foreach=True`；`Muon` 把
  学习率与维度 scale 拆成两个 0-dim 张量传入编译内核（`_lr_cache` 按
  `(dtype, device)` 每步最多 `fill_` 一次，`_scale_cache` 按矩阵形状常驻），
  `weight_decay` 也并入同一个编译内核，不同形状的参数不再互相触发 `fill_`。
- **数据侧优化**：
  - `ChunkedTokenStream` 的 token 缓冲改用 `array('q')`（8 B/token，无 Python
    int 对象开销），`_drain_buffer` 用 `torch.frombuffer` 零拷贝视图后 `clone`，
    避免对整块 Python list 逐元素建张量；`_extract_ids` / `_normalize_item` 对
    tensor、numpy 数组、array、dict 记录不再先转成 Python list；
    `shard_by_rank` 对已是 list 的输入不再整体复制（`world_size==1` 直接返回原对象）。
  - `CodonSFT(cache_bytes=64 MiB)`：对 `__getitem__` 构建好的 batch 做按张量字节
    估算的 LRU 缓存，跨 epoch 直接命中；`cache_bytes=0` 关闭，`clear_cache()` 手动清空。
    实测 64 行/16 batch：冷 epoch 约 24.7→24.0 ms，热 epoch 约 27.6→0.01 ms。
  - `TextFileDataset(token_cache_bytes=64 MiB)`：按条目缓存 tokenize 后的 segment
    （LRU），避免每 epoch 重复读文件+编码；`token_cache_bytes=0` 关闭，
    `state_dict()/load_state_dict()` 保留该字段并在值变化时清空缓存。
  - `Session.to_tensors` 向量化：labels/attention_mask 由一次张量构造 + 布尔掩码赋值
    生成，`*_patch_indices` 由 `torch.nonzero` 得到；实测 0.84→0.22 ms/sample。
  - `PackedTokenizer.apply_chat_template` 对**单条纯文本消息**做有界 LRU 编码缓存
    （上限 1024 条，key 含消息字典、`add_generation_prompt`、kwargs、`safe_rules`
    与 `safe_escape` 快照），返回列表副本；多消息/多模态 content/非标量 kwargs 走
    未缓存路径。`set_chat_template` 重建 fast tokenizer 时清空缓存。常见重复 system
    prompt 的 SFT 冷 epoch 实测 42.3→22.3 ms（64 行）。
  - SFT 多卡下 `_shard_stage_dataset` 对 map-style 数据集返回 `_LazyRankShard`
    惰性视图（首次访问时才构建本地 batch，`setup()`/epoch 开始不再一次性编码全部
    本地 batch）；list/tuple 输入仍返回分片后的 list，索引与 `shard_by_rank`
    的 `pad=True` 循环补齐语义一致。

### 联合优化器（Muon + AdamW）

`codon/optim/joint.py` 提供 `JointOptimizer` 与 `build_muon_adamw`，把 Muon 与 AdamW
封装成一个 `torch.optim.Optimizer`：一个 scheduler 即可同时缩放两组学习率，更新仍由
各自子优化器执行。

- `JointOptimizer({'adamw': adamw_opt, 'muon': muon_opt})`：子优化器名字与参数集合必须
  互不重叠，名字必须非空且为 `Optimizer` 子类；`step()` 依次调用各子优化器（closure
  只求值一次），`zero_grad()` / `sync_from_params()` 转发到所有子优化器；
  `state` 是子优化器状态的实时只读视图（`_ChildStateView`，不再每次访问重建合并
  dict，也不会像 `ChainMap` 那样在 `defaultdict` 上为别的子优化器的参数插入空条目）；
  `state_dict()` 形如
  `{'__joint_optimizer__': 1, 'optimizers': {name: child_state, ...}, 'kinds': {...}}`。
  `load_state_dict` 校验标记、子优化器名字与类型，并**克隆**状态张量（避免与源 dict
  共享 momentum buffer），加载后重建扁平的 `param_groups`。
  `replace_children()` 用于给子优化器换壳（例如套 ZeRO wrapper），要求名字与管理的
  参数集合（含未分片全量参数）保持不变，并保持原有子优化器顺序（扁平
  `param_groups` 与 `step()` 顺序不变）。
- `build_muon_adamw(named_params, *, lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
  weight_decay=0.1, fused=None, muon_lr=None, muon_lr_multiplier=1.0,
  muon_momentum=0.95, muon_nesterov=True, muon_ns_steps=5, muon_weight_decay=0.0,
  exclude_muon_fn=None)`：`exclude_muon_fn(name, param)` 为真时排除；默认排除名字含
  `emb` 或以 `proj_out.weight` 结尾的参数。剩余 2-D/4-D 参数进入 Muon（学习率默认
  `lr * muon_lr_multiplier`，也可用 `muon_lr` 直接指定）；1-D/0-D 或名字含 `norm` 的
  参数进入 AdamW `weight_decay=0` 组，其余进入 AdamW decay 组。`param_groups` 按
  `[adamw decay, adamw no_decay, muon]` 排列（空组不建），scheduler 直接作用在联合
  optimizer 上即可让 Muon 与 AdamW 的学习率保持固定比例。
- `PretrainConfig(joint_optimizer=True)`（要求 `use_muon=True`）：backbone 优化器变为
  `optimizers['backbone'] == JointOptimizer({'adamw': ..., 'muon': ...})`，调度器只有
  `_schedulers['backbone']`（不再有单独的 `optimizers['muon']` / `_schedulers['muon']`）；
  EP 专家 `ep_experts` 与 Engram 表 `engram_tables` 布局不变。旧 checkpoint（分开保存
  `backbone` 的 AdamW 与 `muon` 状态）在 `_apply_payload` 中通过
  `load_legacy_state_dict` 自动兼容；旧 scheduler 状态只恢复 `last_epoch`，保留新
  scheduler 的 `base_lrs` 以维持 Muon 的 `muon_lr_multiplier` 比例。
- 与 ZeRO-1 组合（`distributed_optimizer=True`）：`PretrainPipeline` 给联合优化器的
  子优化器分别套 `ZeroRedundancyOptimizer`——AdamW 用 `shard_mode='element'`，Muon 用
  `shard_mode='param'`，梯度裁剪由 wrapper 负责；外层仍是同一个 `JointOptimizer`，
  `state_dict`/加载/调度器无需改动。ZeRO element 模式会在 `param_groups` 中委托给
  shadow shard 参数，因此 `ZeroRedundancyOptimizer.managed_params` 暴露原始全量参数
  供 `replace_children` 校验，`load_state_dict` 后会刷新委托的 `param_groups` 引用。
- 测试：`test/test_joint_optimizer.py` 覆盖分类、与分开 Muon/AdamW 的数值等价、
  scheduler 比例保持、state_dict 往返/校验、legacy 优化器 checkpoint 兼容，以及
  2-rank gloo 下 `joint_optimizer + distributed_optimizer` 与单进程参考的对齐和
  分片状态重启。SFT/RL 的 `build_lm_optimizers` 仍是单 AdamW 布局，不自动启用联合
  优化器。

### 多卡并行（EP + ZeRO-1）

`PretrainConfig` / `SFTConfig(distributed_optimizer=True)` 启用 ZeRO-1；`torchrun` 启动
时会经由 `codon.distributed.init_from_env()` 建立进程组（单进程无环境变量时 no-op）。
`setup()` 在进程组未初始化时会尝试 `init_from_env()`。

- **ZeRO-1 分布式优化器**（`codon/optim/zero.py::ZeroRedundancyOptimizer`）：backbone
  AdamW 走 `shard_mode='element'`（参数展平后按 rank 分片优化器状态，`average=True`
  跨 rank 平均梯度/更新），Muon 走 `shard_mode='param'`（按参数贪心分配、全量归约后
  只更新本 rank 参数再广播）。`grad_clip_norm` 在 wrapper 内按 shard 计算全局范数；
  optimizer 加载后调用 `sync_from_params()` 同步分片；`state_dict` 带
  `__zero_redundancy__` 标记并校验 world size/shard mode。
- **EP（专家并行）**：`ParallelMoE.from_moe(moe, ep_group=group)`，或
  `MoEFFN(..., ep_group=group)` / `TransformerMoEDecoder(..., ep_group=group)`。专家按
  连续区间分片到各 rank，token 经 all-to-all dispatch/combine；EP 专家参数单独进
  `optimizers['ep_experts']`（不参与 ZeRO），`train_step()` 在
  `distributed_optimizer=True` 时把其梯度乘 `1/world_size` 以匹配 dense 参数的平均
  语义。`chunk_size` 与 `ep_group` 互斥，细节见 [`docs/block/moe.md`](block/moe.md)
  和 [`docs/block/moe_memory.md`](block/moe_memory.md) 的 Step 3。
- **数据并行按 rank 分片**：`ChunkedTokenStream(data, ..., rank=, world_size=)` 与
  `Stage.build_stream` / `StatefulPlanRunner` 接受 rank/world，按
  `global_index % world_size == rank` 只处理本 rank 的记录；Pretrain 的
  `_ensure_runner` / `iterate_epochs` 从 `codon.distributed.rank_world()` 取值传入。
  SFT 的 `iterate_epochs`（`_shard_stage_dataset`）与 DPO/GRPO 的
  `shard_batches` 同样按 rank 取 `items[rank::world]`；RL 先做全局同种子 shuffle，
  保证各 rank 看到同一排列后再取本地样本。当使用 ZeRO 或 EP（步内有 collective）时，
  本地样本会循环补齐到 `ceil(len/world)`，保证所有 rank 步数一致（`pad=True`）；
  纯数据并行且无步内 collective 时不补齐。
  - **SFT 多卡**：`SFTConfig(distributed_optimizer=True)` 使用 `ZeroRedundancyOptimizer`
    包裹 dense 优化器，EP 专家另建 `optimizers['ep_experts']`，Engram 表另建
    `optimizers['engram_tables']`（RowSparseAdam）；`optimizers()` 返回全部优化器。
    ZeRO 下梯度裁剪由 wrapper 负责 dense 部分，`train_step` 只再裁剪 EP 专家。
  - **RL 多卡**：`DPOConfig` / `GRPOConfig` 同样接受 `distributed_optimizer` 与
    `optimizer_fused`；`build_lm_optimizers` 按参数分组并可返回三个优化器
    （`main` / `ep_experts` / `engram_tables`），ZeRO 状态按 rank 保存/恢复。
    GRPO 在分布式下会让各 rank 同步执行相同的内层迭代次数（无有效组时跑 dummy 前向），
    但 EP + GRPO 的 rollout 长度仍要求各 rank 行为一致；未验证组合请先单卡跑通。
  - **外部 DDP 下的 EP 梯度语义**：`scale_ep_expert_grads` 只在 pipeline 自己构建
    `ZeroRedundancyOptimizer`（`distributed_optimizer=True` 且 `world>1`）时把 EP 专家
    梯度乘 `1/world`，以匹配 ZeRO 对 dense 梯度按 world 平均的语义。若使用外部
    `torch.nn.parallel.DistributedDataParallel` 且 `distributed_optimizer=False`，
    DDP 只平均被包装的复制参数梯度，EP 专家参数是本 rank 副本/分片，**不会**被 DDP
    平均；此时需要调用方在 `backward()` 后自行做等价缩放/归约（例如对 EP 专家梯度
    乘 `1/world` 后再 `optimizer.step()`，或接入 EP 感知的通信 reducer）。Engram
    分片表沿用 `prepare_sharded_grads_for_ddp()`；其它未走 ZeRO 的复制参数需由外部
    DDP 或手动 `all_reduce` 处理。
  - **梯度累积与多卡**：`grad_accum_steps > 1` 时每 rank 只在自己的微批上累积；各
    rank 的有效 token 数可能不同，损失加权与梯度平均按本地 token 占比进行。
- **限制**：FSDP/全参数分片、EP+TP/PP、FP8（Hopper）尚未实现；
  `MotifA2(..., ep_group=group)` / `BasicBlock(..., moe_ep_group=group)` 已透传
  `ep_group`（`MotifA2` 固定 2 个专家，最多 2 卡 EP）；EP/ZeRO 的验证测试为
   `test/test_expert_parallel.py`、`test/test_zero_optimizer.py`（gloo 2 rank CPU）。

**Checkpoint 命名与分片解耦**：Pretrain/SFT/RL 在使用 ZeRO-1（`distributed_optimizer`）
且 `world > 1` 时，即使 Engram 表没有触发分片，optimizer 状态也是 rank 本地的，因此
每个 rank 写 `<ckpt>.rank{rank}.pt` 并只自动恢复自己的分片文件（不会回退到非分片
`last.pt`，避免把 rank-local optimizer shard 当成全局状态加载）。Engram 表大小触发的
自动分片（`auto_shard_threshold_bytes`）与 ZeRO 分片是两条独立条件：任一成立即按 rank
分文件；用户显式传入带 `.rankN.pt` 后缀的路径时原样使用。SFT/RL 同样通过
`<ckpt>.rank{rank}.pt` 保存/恢复，恢复要求 world size 与原保存一致。`stream_shards`
开启时上述 rank 文件路径变成同名目录（内含 `meta.pt` 与 `shard-*.pt`）。

### 大表 checkpoint 自动分片

`sharded_checkpoint=True` 时每个 rank 只写本 rank 持有的表分片（`<ckpt>.rank{rank}.pt`），
避免 rank0 gather 全表；但它只对「带分片参数的 Engram」有效。为了不靠人肉判断，
`PretrainConfig` 新增：

- `auto_shard_checkpoint: bool = True`；
- `auto_shard_threshold_bytes: int = 2 GiB`（按本 rank 实际持有的表字节数，含分片放大）。

表字节数超过阈值时自动按分片模式存/恢复：`state_payload` 走 `engram_shards` 分支、
`save_checkpoint` 写 `.rank{rank}.pt`、自动续训查 `last.pt.rank{rank}.pt`。阈值设 0 或
`auto_shard_checkpoint=False` 可显式关闭，`sharded_checkpoint=True` 始终优先。5.7B 参数的
fp32 码表约 22.8 GiB——旧默认（整表 gather 到 rank0 内存）会直接 OOM，新默认超过 2 GiB
就分片。

### autocast dtype 与归一化融合

- `BasicPipeline.train()` 的 autocast 按模型参数 dtype 选择（fp16 权重用 fp16，其余 bf16），
  不再一律 bf16；`PretrainPipeline` / `SFTPipeline` 的 `train_step` 共用 `_amp_dtype()`。
- `codon.block.norm.RMSNorm` / `LayerNorm` 在调用融合 `rms_norm` / `layer_norm` 前把权重
  cast 到输入 dtype（梯度原样回传 fp32 参数），消除
  `Mismatch dtype ... Cannot dispatch to fused implementation` 警告并恢复融合内核；
  `MultiHeadAttention` 的逐头 QK-norm 改用 `NativeRMSNorm`（`nn.RMSNorm` + 同一 cast，
  保持 `weight` 参数名，旧 checkpoint 可直接加载）。
- `MultiHeadAttention` 在 QK-norm（autocast 下被提升为 fp32）之后、RoPE 之前把
  Q/K 恢复为 autocast 计算 dtype（fp16/bf16），V 在进 attention 前同样恢复，再进行
  attention 与 KV cache 更新，避免半精度训练实际以 fp32 做 RoPE/attention。
  `codon.ops.attention.apply_attention` 对受支持的 CUDA
  fp16/bf16 形状（`head_dim <= 128` 且为 8 的倍数、compute capability ≥ 8、
  `dropout` 为 0 或 1/16 的整数倍——cuDNN dropout mask 只有 1/16 分辨率，0.1 这类
  概率会被判定为不适用并回退默认后端，避免 `torch.compile` 下 fake-tensor 调用直接
  报 `No available kernel`）显式尝试 `SDPBackend.CUDNN_ATTENTION` 融合内核，不支持时
  回退默认后端顺序；可用 `CODON_DISABLE_CUDNN_ATTENTION=1` 关闭该 opt-in。
- **融合 RoPE**（`codon.ops.rope`）：`RotaryEmbedding.forward` 在 CUDA + Triton 可用且
  输入为 fp16/bf16/fp32、`cos/sin` 沿前导维广播（标量 `start_pos` 的 prefill/decode
  路径）、最后一维连续时，用单个 Triton kernel 同时完成前向与反向
  （替代 eager 的 `x*cos + rotate_half(x)*sin` 多次逐元素 kernel）。支持 3D/4D
  输入、任意前导 stride（`reshape_q` 产生的非连续 q/k 布局无需 copy）和部分旋转
  （`rope_dim > 0` 的最后一段 slice）。`positions=...` 逐 batch 路径、维度不匹配、
  CPU 张量、ONNX/torch.compile tracing 时自动回退 eager 公式。可用
  `CODON_DISABLE_FUSED_ROPE=1` 关闭（见 `codon.ops.rope.fused_rope_eligible`）。
  `test/test_fused_rope.py` 校验前/反向与 eager 等价（fp32/bf16/fp16、非连续布局、
  部分旋转、decode 位置一致、FourierRoPE 与 autocast attention）。MotifA1
  8 层 D=768 bf16 训练步实测约 34ms（eager RoPE 约 35–36ms）。

### RL 管线（DPO / GRPO）

两个 RL 管线共用一个优化器构造器：

```python
build_lm_optimizers(model, *, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8,
                    table_lr=None, table_weight_decay=0.0,
                    distributed_optimizer=False, grad_clip_norm=None,
                    optimizer_fused=None)
    -> ({"main": AdamW | ZeroRedundancyOptimizer,
         "ep_experts": AdamW | absent,
         "engram_tables": RowSparseAdam | absent}, table_param_ids)
```

含 Engram 的模型不再把码表塞进稠密 AdamW：表打开 `sparse_grad=True` 交给
`RowSparseAdam`（只更新被查找的行），稠密参数走 `build_adamw`（CUDA 自动融合）。
`optimizers()` 返回全部优化器，checkpoint 按名字保存/恢复，旧版单 `optimizer` 键仍兼容。
`distributed_optimizer=True`（需先 `torch.distributed` 初始化）把 `main` 包进 ZeRO-1；
EP 专家参数仍单独放 `ep_experts`，其梯度乘 `1/world` 以匹配 dense 平均语义；Engram
表仍由 `RowSparseAdam` 管理且不参与 ZeRO。
`compile_ref=True`（默认，CUDA 生效）把 reference 模型的前向 logprob 编译成一个函数——
ref 每个 batch 要跑 2~4 次，这部分收益最大。RL 不接 `grad_accum_steps`（rollout 天然
按 prompt 切微批，`num_iterations` 内复用同一批 logprob）。

注意：融合 AdamW 的 flatten/临时缓冲会多占显存（单测里 1771 vs 1366 MB，端到端因为
峰值由激活主导，反而便宜一些）；显存吃紧时保持 `optimizer_fused=False`。

### 深栈训练步：先看是不是 dispatch 受限

`compiled` / `compile_step` 都接受 `compile_mode`（`PretrainConfig.compile_mode`，
取 `torch.compile` 的 `default` / `reduce-overhead` / `max-autotune`）。
对 `codon.exp.block.hyper_lastest.BasicBlock` 这种「4 条 hyper stream × 4 个子层 ×
KDA/MoE」的深栈，**一步要发近 2 万个 kernel**，瓶颈在派发而不是算力：
`torch.profiler` 显示 GPU 忙碌 99.5 ms、墙钟 343 ms，GPU 利用率不到 30%。

实测（RTX 5070 Laptop 8 GB，bf16 autocast，B=1，`HyperStack(num_blocks=2, dim=768,
num_streams=4, num_kda=3, kda_head_k_dim=128, moe_num_experts=8, moe_hidden_features=2048)`
+ embed/head = 340.9M；L=512；每项 min-of-5）：

| 配置 | fwd | fwd+bwd | clip | opt.step | 整步 | 峰值 |
|------|-----|---------|------|----------|------|------|
| eager | 86.0 | 243.3 | 9.6 | 19.9 | 270.6 ms | 3943 MB |
| `compiled=True`（default） | 29.3 | 65.0 | 7.8 | 19.7 | 115.1 ms | 3279 MB |
| `compiled=True, compile_mode='reduce-overhead'` | — | — | 7.6 | 15.3 | **84.9 ms** | 2636 MB |
| `compile_step=True`（default） | 23.1 | 60.0 | 7.6 | 16.2 | 105.4 ms | 3253 MB |
| `compile_step=True, compile_mode='reduce-overhead'` | — | — | 9.0 | 19.5 | 88.9 ms | 2596 MB |
| 子层编译（`BasicBlock(compile_train=True)`） | 39.0 | 87.2 | 10.5 | 17.4 | 151.3 ms | 3274 MB |

最后一行是介于 eager 和 `compiled=True` 之间的折中（**2.45×**）：把每个
`HyperConnectionBlock` 子层（attn + ffn + 残差流混合）**单独**包一层
`torch.compile(..., dynamic=False)`，只在训练态生效，eval / decode 仍走 eager。
好处是编译单元小、每形状几秒、`state_dict` 的 key 不变（编译器是替换 `forward` 的闭包），
某个子层编译失败只影响它自己；代价是跨子层的常量折叠做不了，所以不如整模型编译快。
`HyperStack(compile_train=True)` 会传给每个 block。单块实测（183.1M，fwd+bwd）：
L=512 123.8 → 50.4 ms（2.45×）、L=2048 168.1 → 89.2 ms（1.89×）。

同一脚本的 dense 对照（8 层 MHA+SwiGLU，66.9M，L=512）：eager 29.5 ms →
`compile_step=True` 14.8 ms（**2.0×**），只有深栈才吃得到 3× 的编译收益。
同一 HyperStack 在 L=1024 上 eager 187.1 ms → `compile_step` 119.6 ms（1.56×，
峰值 5236 MB）——序列越长越接近算力受限，编译的边际收益随之下降。

训练态各模块的 fwd+bwd 拆分（1 个 `BasicBlock`，183.1M，L=512，4 条 stream）：
KDA 子层 15.66 ms × 3 = 47 ms（**57%**）、GQA 子层 1.90 ms、MoE FFN 6.90 ms × 4 = 27.6 ms
（33%）、HC 与残差约 6 ms（7%）。KDA 算子里 chunk 核对 L=512 是 fwd 2.51 / bwd 6.81 ms，
剩下的 6.4 ms 花在 conv / 投影 / 门控的 fwd+bwd 上。

结论与建议：

1. 深栈训练优先开 `compiled=True` 或 `compile_step=True`（2.4–3.2×），比继续抠单个算子收益大；
2. `reduce-overhead` 用 CUDA Graph 摊掉 launch，最快，但它与 GQA 的 flash-attn 反向在本机
   8 GB 上组合会 CUDA 崩溃（dense 模型实测 `_flash_attention_backward` illegal memory
   access），所以 `compile_mode` 默认仍是 `default`，需要时显式打开并自行验证；
3. 剩下的 85 ms 里，`clip_grad_norm_`（7.6 ms）与融合 AdamW（19.5 ms）已是单 kernel 级，
   再往下要动 KDA 的反向或给 MoE 训练路径上 fused kernel。KDA 那条已经做了：
   把 KDA 子层在训练态交给 `torch.compile`（`BasicBlock(kda_compile_train=True)`，
   见 [`docs/block/kda.md`](block/kda.md) 的「训练：`compile_op` / `compile_train`」），
   子层 fwd+bwd L=512 15.4 → 5.3 ms、整块 1.49×、340.9M 整模型 L=512 整步
   369.9 → 246.9 ms。它是 `compiled=True` 之外的一个「只编译一块」的折中：
   编译单元小、每形状几秒、不占 CUDA Graph pool。两者不要叠加。
   再往上一层的中档方案是**子层编译**（`compile_train=True`，见上表）：整步 151.3 ms
   （2.45×），比只编译 KDA 的 1.50× 多覆盖了 MoE 与 HC 那 40% 的时间，
   又不必像 `compiled=True` 那样整模型一个 graph。三者不要叠加，按
   eager < `kda_compile_train`（1.50×）< `compile_train`（2.45×）<
   `compiled=True`（3.2×）/ `reduce-overhead`（4.4×）挑一个。

另外：`codon/ops/attn_cuda/kda.py` 的两个算子在 autocast 下曾被压成 bf16 的 `@` 写回
fp32 缓冲（`Index put requires the source and destination dtypes match`），现已用
`_disable_autocast` 包住算子体——训练脚本的「bf16 参数 + bf16 autocast + 反向」是默认形态，
见 `test/test_attention_kda.py::test_train_step_under_autocast`。

---

## 生命周期、检查点与恢复契约

中断（Ctrl+C / `KeyboardInterrupt`）、异常与正常结束三种收尾路径互斥：

| 结束方式 | `state.phase` / `state.interrupted` | 自动检查点 |
| --- | --- | --- |
| 正常跑完 | `FINISHED` / `False` | `final.pt` + `last.pt` |
| 异常抛出 | 停在 `TRAINING`（不改成 `FAILED`） / `False` | `emergency.pt` + `last.pt` |
| Ctrl+C | **`INTERRUPTED`** / `True` | `interrupted.pt` + `last.pt`（不再写 `final`/`emergency`） |

`BasicPipeline.train()` 捕获 `KeyboardInterrupt` 后保留 `INTERRUPTED`，共享的
`codon.pipeline.callbacks.AutoCheckpoint` 在 `on_train_end` 里看到 `pipeline.state.interrupted`
就直接返回——`on_interrupt` 已经存过盘，所以中断不会重复保存，也不会被误当成正常结束写
`final.pt`。Pretrain / SFT 的检查点回调都是它的子类：Pretrain 直接复用，
SFT 额外在每阶段 epoch 跑完时导出阶段权重。

进度条（`ProgressBar`）与检查点回调（`AutoCheckpoint`）都集中实现在
`codon/pipeline/callbacks.py`；Pretrain / SFT 只用子类定制 `_total` / `_postfix`
（epoch 预算、`Seq`、`Stage`）和 `on_epoch_end`，保存策略只有一份实现。

检查点命名与保留：

- 文件总是 `<ckpt_dir>/<tag>.pt`；`last.pt`、`interrupted.pt`、`emergency.pt` 是
  "最新一份"的滚动文件，**不参与 `keep_last` 清理**（每步/每次结束覆盖写，不会堆积）；
  周期性 `step_XXXX.pt` 才按 `keep_last` 删旧。
- `save_checkpoint()` 返回**实际写入的路径**（分片模式下在末尾追加 `.rank{rank}.pt`；
  `stream_shards=True` 时该路径是一个目录，含 `meta.pt` 与 `shard-*.pt`）；回调把
  返回值记进自己的清单，`keep_last` 清理不会删错文件/目录。

恢复顺序（`resume_from=` 或自动读 `last.pt`）：

1. `load_checkpoint()` 只把 payload 缓存进 `_pending_payload`（此时 optimizer 还没建）；
2. `setup()` 建好 model/optimizer/scheduler 后调用 `_apply_payload()`；
3. 先加载 `model` 状态，但**跳过 `*.tables` 键**（Engram 表形状随分片/world size 变化）；
   再从 `engram`（默认，rank0 存全表）或 `engram_shards`（`sharded_checkpoint=True`，
   每 rank 存本片）单独恢复表。表名按 `named_modules()` 的全名匹配（如 `engrams.0`），
   所以手工构造 payload 时要用全名；
4. 最后恢复 optimizer / scheduler / runner 状态（旧版单优化器 checkpoint 的
   `optimizer`/`scheduler` 键也兼容）。
5. checkpoint 的 payload 自带 `plan`（`step_mode`、`global_batch_tokens` 以及每个 stage 的
   `seq_len`/`chunk_len`/`steps`）。续训时如果新 plan 与原 plan 不同（例如修改了
   `--batch-tokens`、`--context` 或 `--step-mode`），会自动按已训练 token 数换算
   `global_step`、stage 进度、epoch 与 scheduler 的 `last_epoch`，保持 token 进度和 LR 连续；
   旧 checkpoint 没有 `plan` 时从 scheduler 的 `total_steps` 与 planner 预算族推断旧的
   tokens/step，推断不唯一会抛出带解决方法的 `ValueError`。runner 的数据游标若与
   `global_step` 明显不一致（例如中断启动留下的旧游标）会被丢弃，从当前 stage 数据重新开始。

几处容易踩的点：

- `evaluate()` 会临时切 `model.eval()`，结束后只在调用前处于训练态时才切回训练态。
- `train()` 不再接受 `grad_accum_steps` / `max_grad_norm` 两个死参数：梯度裁剪由
  `grad_clip_norm` 在各 pipeline 的 `train_step` 内完成，梯度累积需要在自定义
  `train_step` 里自己管 `zero_grad()` 的时机。
- 手动调用 `pipeline.setup()` 后再 `train()` 不会重复初始化（`setup()` 会置
  `_setup_done`），不会重建优化器、也不会重复注册进程退出兜底保存。
- 全库覆盖现状：Pretrain 覆盖 `compiled` / `compile_step`（含 `compile_mode='auto'`）/
  梯度检查点 / 分块交叉熵 / 融合 AdamW / Muon /
  Engram 稀疏表优化器 / 梯度累积 / 自动分片检查点 / EP + ZeRO-1 分布式优化器 /
  rank 分片数据流 / 流式分片 checkpoint / 延迟指标同步；
  SFT 覆盖 `compiled=None` 自动编译（CUDA）/ `compile_step` / 融合
  AdamW / 梯度检查点 / 分块交叉熵 / LoRA + 冻结塔 / 梯度累积 / EP + ZeRO-1 /
  rank 分片数据流 / 流式分片 checkpoint；DPO/GRPO 覆盖
  Engram 感知优化器、ref 编译、GRPO 批量 rollout 与 old-logprob 复用（不接梯度累积）、
  EP + ZeRO-1 与 rank 分片数据流；
  Pretrain/SFT 均支持 `prefetch_batches` 数据预取、异步
  `save_checkpoint(wait=False)` 与 `stream_shards=True` 流式分片；数据侧支持
  `CodonSFT(cache_bytes=)` / `TextFileDataset(token_cache_bytes=)` 的 LRU 缓存、
  tokenizer 单消息编码缓存、`Session.to_tensors` 向量化和 SFT 惰性 rank 分片视图；
  `generate()` 在 CUDA 上可启用 `DecodeGraph`（静态 KV 窗口 + graph replay）加速解码。

## 注意事项

1. **LoRA 与冻结塔**：`lora=LoRAConfig(target='all-linear')` 会把冻结的视觉 / 音频塔里的
   `nn.Linear` 一起包上 LoRA（`freeze_backbone` 随后只放开 `lora_` / `dora_` 参数），
   等于顺带适配编码器。不想要这个行为就显式排除：
   `LoRAConfig(target='all-linear', module_exclude=['vision', 'audio'])`。
2. **`compiled=True`**：两个模态塔已经用 `@torch.compiler.disable` 留在图外；占位符注入
   本身是数据相关的 in-place scatter，`dynamic=True` 下按 batch 形状反复编译不划算，
   多模态训练建议 `compiled=False`。
3. **多模态 SFT 数据**：`CodonSFT` / `MotifSFT` 目前只把文本 turn（`input` / `content` /
   `cot`）拼进 `Session`，不会解析媒体列；要真正喂图，需要数据集把媒体项写成
   `{'type': 'image', 'image': tensor}` / `{'type': 'audio', 'audio': mel}` 的内容列表
   （`Session` 与 `normalize_messages` 已经支持这两种形态）。
4. **模态位置不算 loss**：展开出来的占位符 `ignore_mask=True`，`labels` 为 `-100`，
   不需要额外处理。
5. **Windows 上 CPU 侧 `torch.compile`**：inductor 的 C++ 后端要用 MSVC 编译，
   普通 PowerShell 直接跑会报 `yvals.h: fatal error C1083: 无法打开包括文件: "crtdbg.h"`
   （`INCLUDE` 里没有 UCRT）。在
   `"…\VC\Auxiliary\Build\vcvars64.bat"` 初始化过的环境里启动 Python 即可；
   CUDA 上走 triton 不受影响。
6. **`sharded_checkpoint=True` + 自动续训**：每个 rank 各写 `<ckpt>.rank{rank}.pt`，
   恢复要求 world size 一致；rank0 的 `engram` metadata 仍带全表，跨 world size
   恢复用它而不是分片文件。

---

## 图片训练管线 (Image Pipelines)

`codon.pipeline.image` 提供三个基于 `ImageDataset` 的端到端训练任务：

* **classification**：ResNet / ConvNeXt / MobileNetV3 / DINOv3ViT 图像分类；
* **autoencoder**：MotifV1 图像自编码（重建 + 量化 + 可选感知 / GAN 损失）；
* **diffusion**：DiT 图像扩散（pixel / latent，DDPM / flow matching，可选 REPA）。

三者共享 `ImagePipelineBase`（模型 / EMA / 优化器与 scheduler / 梯度累积 / 检查点 /
metrics 记录）和 `ImageConfig`（`OptimizerMixin + CompileMixin + CheckpointMixin`
+ 图片公共字段），训练循环沿用 `BasicPipeline` 的 `setup → train_step → autosave` 约定。

### CLI

```bash
# 分类
python start/image.py --task classification --data ./data/imagenet \
    --backbone resnet --epochs 10 --batch-size 64

# 自编码器（GAN 权重为 0 时退化为纯 VQ-AE）
python start/image.py --task autoencoder --data ./data/images \
    --epochs 10 --batch-size 32 --recon-weight 1 --quant-weight 1

# 像素空间 flow matching
python start/image.py --task diffusion --data ./data/images --mode pixel \
    --diffusion-type flow --image-size 16 --dit-kwargs '{"hidden_size":256,"depth":6,"num_heads":8}'

# latent DiT + REPA（冻结 MotifV1 自动编码器与 DINOv3 特征编码器）
python start/image.py --task diffusion --data ./data/images --mode latent \
    --diffusion-type ddpm --repa-weight 0.5 --repa-depth 4
```

### Python 示例

```python
from codon.data.image import ImageDataset
from codon.pipeline.image import (
    ImageClassificationConfig, ImageClassificationPipeline, ImageToTensor,
)

dataset = ImageDataset('./data/train', transforms=ImageToTensor(224, '-11'))
config = ImageClassificationConfig(
    backbone='convnext',
    backbone_kwargs={'variant': 'tiny'},
    num_classes=len(dataset.classes),
    batch_size=32,
    max_steps=1000,
    ckpt_dir='./ckpt/cls',
)
pipeline = ImageClassificationPipeline(config)
pipeline.train(dataset, num_epochs=10, use_amp=True)
```

### 配置要点

| 任务 | 配置类 | 说明 |
|------|--------|------|
| 公共 | `ImageConfig` | `compiled`、优化器 / scheduler、`use_ema`、`ema_decay`、`batch_size`、`value_range`、`num_workers`、`persistent_workers`、`prefetch_factor`、`ckpt_dir` |
| 分类 | `ImageClassificationConfig` | `backbone`、`backbone_kwargs`、`num_classes`、`feature_dim`、`dropout` |
| 自编码 | `ImageAutoencoderConfig` | `autoencoder_type`、`autoencoder_kwargs` / `model_kwargs`、`recon_loss`、`recon_weight`、`quant_weight`、`perceptual_weight`、`adv_weight` |
| 扩散 | `ImageDiffusionConfig` | `mode` (`pixel` / `latent`)、`diffusion_type` (`ddpm` / `flow`)、`num_train_timesteps`、`dit_kwargs`、`repa_weight`、`repa_depth`、`eval_guidance_scale`、`eval_num_steps` |

* `value_range` 支持 `'01'` 与 `'-11'`；扩散管线要求 `'-11'`，latent 模式下内部自动在
  `[-1, 1]` 与 autoencoder 的输入范围 `[0, 1]` 之间转换。
* `ImageDataset` 的 transform 用 `ImageToTensor(image_size, value_range)` 即可；
  默认 `collate_image_items` 生成含 `image` / `label` 的 batch dataclass。
* 扩散的 REPA 在 `repa_weight > 0` 时启用：对 `model.blocks[repa_depth - 1]` 输出
  与冻结 DINOv3ViT 特征做负余弦对齐；`repa_encoder_kwargs` 透传给编码器构造。
* `compiled` / `compile_mode` / `use_amp` / `grad_accum_steps` 与文本管线一致；
  `ckpt_dir` 下自动保存 `last.pt` / `final.pt`，`resume_from` 或 `train()` 自动恢复。
* `num_workers > 0` 时默认复用 DataLoader 及其 worker（`persistent_workers=True`），
  `prefetch_factor` 默认 2；`IterableDataset`（如 `TarAudioIterableDataset`）会自动
  关闭 shuffle。`persistent_workers=False` 可以恢复为每个 epoch 新建 worker。

旧的 `codon.kit.train.vision.auto_vision_train` 已移除，请使用
`ImageAutoencoderPipeline`（训练步 / 梯度累积 / 检查点 / EMA / 评估均已内置）。

---

## 音频训练管线 (Audio Pipelines)

`codon.pipeline.audio` 提供三个基于 `codon.data.audio.AudioDataset` 的端到端训练任务：

* **classification**：支持 `encoder='whisper_tiny'`（Whisper 编码器 + 均值池化）和
  `encoder='ecapa_tdnn'`（ECAPA-TDNN 说话人嵌入网络）两种编码器；输入为 80-bin
  log-mel，默认未加载远程权重，可通过 `pretrained=True`（或 CLI `--pretrained`）调用
  `from_remote()`（ECAPA-TDNN 会加载 SpeechBrain `spkrec-ecapa-voxceleb` 权重并自动
  remap key）；分类头支持 `linear`、`cosine`、`aam`（AAM-Softmax，可配 margin/scale）；
* **autoencoder**：音频自编码器重建（`autoencoder_type='dac'` 另含量化损失；
  `autoencoder_type='causal_audio_vae'` 训练 42M CausalAudioVAE）；
* **diffusion**：DiT 音频扩散，支持 `mode='waveform'` / `'latent'`（latent 模式用冻结的
  DAC 编码），`diffusion_type='ddpm'` / `'flow'`，采样支持 CFG，可选 WhisperTiny REPA。

三者共享 `TaskPipelineBase`（`codon.pipeline.common`，模型 / EMA / 优化器与 scheduler /
梯度累积 / 检查点 / metrics 记录）和 `AudioPipelineBase`（audio collate / batch 归一化），
训练循环沿用 `BasicPipeline` 的 `setup → train_step → autosave` 约定。

### 数据与预处理

`AudioDataset` 支持三种目录布局：类别文件夹（`root/<class>/*.wav`，自动生成 `classes`）、
平铺目录（无标签）以及 CSV/TSV/JSONL manifest（含 `audio`/`path` 与可选 `label` 列）。
也支持直接读取 TAR 归档（`.tar`、`.tar.gz`/`.tgz` 等）：`AudioDataset('data/audio.tar.gz', ...)`
会自动返回 `TarAudioDataset`，压缩包首次使用时解压到 `<归档目录>/.codon_cache/archives/`
并按路径/大小/mtime/扩展名缓存；也可以用 `mode='direct'` 直接随机读取未压缩 `.tar`。
manifest 路径支持相对/前缀路径（精确路径、后缀或唯一 basename 匹配），Wenet 风格
`utt_id wav_path txt_path` 的 `.lst` 列表也可直接使用，缺失成员默认跳过
（`skip_missing=True`）。需要单遍流式读取压缩包时使用 `TarAudioIterableDataset`：

```python
from codon.data.audio import AudioDataset, TarAudioIterableDataset, AudioToWaveform

waveform = AudioToWaveform(sample_rate=16000, duration=1.0)
dataset = AudioDataset('./data/audio.tar.gz', sample_rate=16000, transforms=waveform)
stream = TarAudioIterableDataset('./data/audio.tar.gz', sample_rate=16000,
                                 transforms=waveform, shuffle_buffer=256)
```

常用组合：

```python
from codon.data.audio import AudioDataset, AudioToWaveform, WaveformToMel

# 分类：波形定长 -> Whisper log-mel [80, max_frames]
dataset = AudioDataset('./data/train', sample_rate=16000, transforms=[
    AudioToWaveform(sample_rate=16000, duration=30.0),
    WaveformToMel(num_mel_bins=80, sample_rate=16000, max_frames=3000),
])

# 自编码 / 扩散：只做定长波形（扩散 latent 模式在 pipeline 内调用 DAC）
dataset = AudioDataset('./data/audio', sample_rate=44100, transforms=[
    AudioToWaveform(sample_rate=44100, duration=1.0),
])
```

`AudioToWaveform` 负责单声道/定长（短补零、长截断），`WaveformToMel` 缓存 torchaudio
的 MelSpectrogram 组件并输出 `log10(clamp(mel, min=1e-10))`，不足 `max_frames` 以 `-10` 补齐。
`collate_audio_items` 会把 batch 整理为 `AudioItem(audio=[B,C,T], label=[B]|None, path=None)`。
当 transform 列表中首个变换为固定裁剪的 `AudioToWaveform` 时，音频数据集只解码所需
前缀样本（`load_audio(..., num_samples=N)`），避免对长音频做无用的全量解码。

### CLI

```bash
# 分类（默认 16kHz / 30s / 80 mel；Whisper 默认未预训练）
python start/audio.py --task classification --data ./data/speech --encoder whisper_tiny \
    --epochs 10 --batch-size 32 --pretrained

# ECAPA-TDNN 说话人分类（AAM-Softmax 头）
python start/audio.py --task classification --data ./data/speech --encoder ecapa_tdnn \
    --encoder-kwargs '{"channels":[256,256,256,256,768],"embedding_dim":192}' \
    --classifier-head aam --aam-margin 0.2 --aam-scale 30 --epochs 10

# DAC 自编码器
python start/audio.py --task autoencoder --data ./data/audio \
    --recon-loss l1 --recon-weight 1 --quant-weight 1 --epochs 10

# CausalAudioVAE 自编码器（默认 16kHz / 1s；--random-crop 随机裁剪长音频）
python start/audio.py --task autoencoder --data ./data/audio \
    --autoencoder-type causal_audio_vae --sample-rate 16000 --random-crop \
    --epochs 10 --batch-size 16

# 波形空间 flow matching
python start/audio.py --task diffusion --data ./data/audio --mode waveform \
    --diffusion-type flow --dit-kwargs '{"hidden_size":256,"depth":6,"num_heads":8}'

# latent DiT + REPA（冻结 DAC 与 WhisperTiny，默认 44.1kHz / 1s）
python start/audio.py --task diffusion --data ./data/audio --mode latent \
    --diffusion-type ddpm --repa-weight 0.5 --repa-depth 4 \
    --repa-encoder-kwargs '{"model_dim":384,"num_layers":4,"num_heads":6,"ffn_dim":1536}'
```

`--dit-kwargs` / `--encoder-kwargs` / `--model-kwargs` / `--autoencoder-kwargs` /
`--repa-encoder-kwargs` 都接受 JSON dict；扩散任务加 `--sample-out out.wav` 可在训练结束后
用 `pipeline.sample(...)` 生成样本并按 16-bit PCM 写盘（多样本自动加 `_0/_1/...` 后缀）。

### Python 示例

```python
from codon.data.audio import AudioDataset, AudioToWaveform, WaveformToMel
from codon.pipeline.audio import AudioClassificationConfig, AudioClassificationPipeline

dataset = AudioDataset('./data/train', sample_rate=16000, transforms=[
    AudioToWaveform(sample_rate=16000, duration=30.0),
    WaveformToMel(num_mel_bins=80, sample_rate=16000, max_frames=3000),
])
config = AudioClassificationConfig(
    encoder='whisper_tiny',
    encoder_kwargs={'model_dim': 384, 'num_layers': 4, 'num_heads': 6,
                    'ffn_dim': 1536, 'max_source_positions': 1500},
    num_classes=len(dataset.classes),
    batch_size=32,
    max_steps=1000,
    ckpt_dir='./ckpt/audio_cls',
)
pipeline = AudioClassificationPipeline(config)
pipeline.train(dataset, num_epochs=10, use_amp=True)

# ECAPA-TDNN 分类（小配置示例）
ecapa_config = AudioClassificationConfig(
    encoder='ecapa_tdnn',
    encoder_kwargs={'in_channels': 80, 'channels': 256, 'embedding_dim': 192,
                    'num_blocks': 3, 'res2_scale': 8},
    num_classes=len(dataset.classes),
    classifier_head='aam', aam_margin=0.2, aam_scale=30.0,
    batch_size=32, ckpt_dir='./ckpt/audio_ecapa',
)
pipeline = AudioClassificationPipeline(ecapa_config)
pipeline.train(dataset, num_epochs=10)
```

### 配置要点

| 任务 | 配置类 | 说明 |
|------|--------|------|
| 公共 | `AudioConfig` | `compiled`、优化器 / scheduler、`grad_accum_steps`、`use_ema` / `ema_decay` / `eval_use_ema`、`sample_rate`、`duration`、`batch_size`、`num_workers`、`persistent_workers`、`prefetch_factor`、`ckpt_dir` |
| 分类 | `AudioClassificationConfig` | `encoder` (`whisper_tiny` / `ecapa_tdnn`)、`encoder_kwargs`、`num_classes`、`feature_dim`、`dropout`、`classifier_head` (`linear` / `cosine` / `aam`)、`aam_margin`、`aam_scale`、`pretrained`、`num_mel_bins`、`max_frames`、`n_fft`、`hop_length` |
| 自编码 | `AudioAutoencoderConfig` | `autoencoder_type` (`dac` / `causal_audio_vae`)、`model_kwargs`、`recon_loss` (`l1` / `l2` / `mse`)、`recon_weight`、`quant_weight` |
| 扩散 | `AudioDiffusionConfig` | `mode` (`latent` / `waveform`)、`diffusion_type` (`ddpm` / `flow`)、`patch_size`、`num_classes`、`class_dropout_prob`、`autoencoder_type` / `autoencoder_kwargs`、`dit_kwargs`、`num_train_timesteps`、`beta_schedule`、`repa_weight`、`repa_depth`、`repa_encoder*`、`latent_scaling_factor`、`eval_guidance_scale` / `eval_num_steps` / `eval_num_samples` |

* 默认采样率 / 时长：分类 `16kHz / 30s`，自编码与 latent 扩散 `44.1kHz / 1s`（`causal_audio_vae` 自编码默认 `16kHz`），波形扩散默认
  `16kHz / 1s`（均可在配置或 CLI 中覆盖）；分类 `num_classes` 缺失时 CLI 会用
  `dataset.classes` 数量自动填充。
* 分类头：`linear` 为普通线性层；`cosine` 为无 margin 的缩放余弦头；`aam` 为
  AAM-Softmax（训练时传入 labels 对目标类角度加 `aam_margin`，整体乘 `aam_scale`）。
  `encoder='ecapa_tdnn'` 时 `encoder_kwargs` 透传给 `ECAPATDNN`（见
  [ECAPA-TDNN](model/ecapa_tdnn.md)）；`pretrained=True` 使用
  `ECAPATDNN.from_remote()` 下载并加载 SpeechBrain 权重。
* `waveform` 扩散直接在 `[-1, 1]` 波形上工作；`latent` 扩散先用 `encode_latent` 编码为
  `[B, latent_channels, T_latent]`（乘 `latent_scaling_factor`），采样后
  `decode_latent` 再裁回训练时长，因此 DAC 的 `sample_rate` / `hop_length` / `latent_channels`
  必须与配置一致。
* REPA 在 `repa_weight > 0` 时启用：冻结 `WhisperTinyAudioEncoder` 对干净波形算 log-mel
  特征，取 `DiT.forward(..., hidden_layer_indices=repa_depth)` 的中间层隐藏状态与目标
  特征做负余弦对齐（特征长度不一致时线性插值到 DiT token 数）；`repa_encoder_kwargs`
  透传给编码器构造，`repa_pretrained=True` 时额外加载远程权重。
* `compiled` / `compile_mode` / `use_amp` / `grad_accum_steps` 与文本 / 图片管线一致；
  `ckpt_dir` 下自动保存 `last.pt` / `final.pt`，`resume_from` 或 `train()` 自动恢复。
