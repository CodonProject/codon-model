# Training Pipelines Documentation

多模态（图片 / 音频）接入 `codon.pipeline.pretrain` 与 `codon.pipeline.sft` 的约定。
占位符语义见 [Session](utils/session.md)，模型侧契约见 `codon/motif/chord/model.py`
与 [Media](utils/media.md)。

---

## Pretrain

```python
@configclass
class PretrainConfig:
    compiled: bool = True
    batch_builder: Optional[Callable] = None     # batch -> (model_kwargs, labels)
    ...
```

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

数据侧：`ChunkedTokenStream` 只产出纯文本 `(inputs, labels)`，多模态需要自带 stream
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
  避免把 `[B*T, V]` 整块复制。`fused_linear_cross_entropy` 也留给能拿到 projection 前
  hidden 的模型。
- **`compile_mode='auto'`**：CUDA 上且模型栈含 HyperStack、不含 GQA 类时选
  `reduce-overhead`（CUDA Graphs 对 dispatch 受限深栈最有用），其余保持 `default`
  （dense GQA 的 attention backward 在 CUDA Graph 下不稳）。
- **数据预取**：`prefetch_batches`（Pretrain/SFT 的 `train()` 参数或
  config 字段，>0 开启）用后台线程按该深度预取 batch；CUDA 下将 CPU batch 固定内存并
  以 `non_blocking=True` 异步 H2D。默认 0 保持同步内联循环。
- **异步 checkpoint**：`BasicPipeline.save_checkpoint(path, wait=False)` 先在调用线程做
  CPU 快照，再由后台线程写文件；`wait_checkpoint()` 等待并抛出后台错误。`AutoCheckpoint`
  的周期 `last.pt` 保存默认异步，`final` / `interrupted` / `emergency` 仍同步。
- **RL 步内优化**：GRPO 一个组的 G 条 completion 合并为一次批量 `model.generate`；
  首个内层迭代的 `new_lp.detach()` 兼作 `old_logprobs`（`num_iterations=1` 时不再额外
  跑一次 no-grad 前向）；GRPO/DPO 的 padding batch 先在 CPU 构造再整块搬运，指标归约合并为
  一次同步。
- **优化器微优化**：`build_adamw` 的 CUDA 非融合回退优先 `foreach=True`；`Muon` 按
  `(dtype, device)` 复用 0-dim `step_size` 张量，数值变化时才 `fill_`。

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

### RL 管线（DPO / GRPO）

两个 RL 管线共用一个优化器构造器：

```python
build_lm_optimizers(model, *, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8,
                    table_lr=None, table_weight_decay=0.0)
    -> ({"main": AdamW, "engram_tables": RowSparseAdam | absent}, table_param_ids)
```

含 Engram 的模型不再把码表塞进稠密 AdamW：表打开 `sparse_grad=True` 交给
`RowSparseAdam`（只更新被查找的行），稠密参数走 `build_adamw`（CUDA 自动融合）。
`optimizers()` 返回全部优化器，checkpoint 按名字保存/恢复，旧版单 `optimizer` 键仍兼容。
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
- `save_checkpoint()` 返回**实际写入的路径**（`sharded_checkpoint=True` 的
  pretrain 会在末尾追加 `.rank{rank}.pt`）；回调把返回值记进自己的清单，`keep_last`
  清理不会删错文件。

恢复顺序（`resume_from=` 或自动读 `last.pt`）：

1. `load_checkpoint()` 只把 payload 缓存进 `_pending_payload`（此时 optimizer 还没建）；
2. `setup()` 建好 model/optimizer/scheduler 后调用 `_apply_payload()`；
3. 先加载 `model` 状态，但**跳过 `*.tables` 键**（Engram 表形状随分片/world size 变化）；
   再从 `engram`（默认，rank0 存全表）或 `engram_shards`（`sharded_checkpoint=True`，
   每 rank 存本片）单独恢复表。表名按 `named_modules()` 的全名匹配（如 `engrams.0`），
   所以手工构造 payload 时要用全名；
4. 最后恢复 optimizer / scheduler / runner 状态（旧版单优化器 checkpoint 的
   `optimizer`/`scheduler` 键也兼容）。

几处容易踩的点：

- `evaluate()` 会临时切 `model.eval()`，结束后只在调用前处于训练态时才切回训练态。
- `train()` 不再接受 `grad_accum_steps` / `max_grad_norm` 两个死参数：梯度裁剪由
  `grad_clip_norm` 在各 pipeline 的 `train_step` 内完成，梯度累积需要在自定义
  `train_step` 里自己管 `zero_grad()` 的时机。
- 手动调用 `pipeline.setup()` 后再 `train()` 不会重复初始化（`setup()` 会置
  `_setup_done`），不会重建优化器、也不会重复注册进程退出兜底保存。
- 全库覆盖现状：Pretrain 覆盖 `compiled` / `compile_step`（含 `compile_mode='auto'`）/
  梯度检查点 / 分块交叉熵 / 融合 AdamW / Muon /
  Engram 稀疏表优化器 / 梯度累积 / 自动分片检查点；SFT 覆盖 `compile_step` / 融合
  AdamW / 梯度检查点 / 分块交叉熵 / LoRA + 冻结塔 / 梯度累积；DPO/GRPO 覆盖
  Engram 感知优化器、ref 编译、GRPO 批量 rollout 与 old-logprob 复用（不接梯度累积）；
  Pretrain/SFT 均支持 `prefetch_batches` 数据预取与异步 `save_checkpoint(wait=False)`。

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
