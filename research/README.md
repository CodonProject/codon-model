# 因果音频编解码器

## 训练代码导航

从项目根目录运行原有命令。训练脚本负责解析用户选择并启动训练，共享逻辑放在下列模块。

| 模块 | 修改场景 |
| --- | --- |
| `start/train_audio.py`、`research/train_pipeline.py` | 分别启动 TinyAudioCodec 和研究模型的训练 |
| `research/audio/config.py` | 模型规模、编解码器配置覆盖、设备选择 |
| `research/audio/options.py` | Pipeline 参数、校验、批量大小与学习率调度步数 |
| `research/audio/runner.py` | 组装数据与训练管线，处理恢复和自动降档 |
| `research/audio/pipeline.py` | 模型输出适配、多损失计算 |
| `research/audio/callbacks.py`、`samples.py` | 进度、定期保存、音频与梅尔谱对照 |
| `research/audio/speaker_data.py` | 加载冻结的音频模型，构造说话人训练和微调样本 |
| `research/checkpoint_io.py` | 提取模型权重，原子写入音频和图像实验检查点 |

新增实验直接导入共享模块。旧脚本可继续从 `research.train_pipeline` 导入原有回调和调度函数。通用模型、损失、算子和基础训练管线分别维护在 `codon/block/vae`、`codon/loss`、`codon/ops/audio` 和 `codon/pipeline/audio`。

## TinyAudioCodec

正式组件从 codon.block.vae 导入，包括 CausalAudioVAE、NearestCausalUpsample、SpeakerEmbedder、TinyImageVAE 和 align_reconstruction。频谱损失位于 codon.loss.audio。正式 AudioAutoencoderPipeline 根据模型声明的 reconstruction_delay 对齐波形及 SNR，spectral_weight 控制频谱项。research 保留旧导入路径及实验性的 ChipLM 对齐和条件解码逻辑。

| 预设 | 编码器 | 解码器 | 含 REPA 头 | 潜变量通道 |
|---|---:|---:|---:|---:|
| 196m | 107,381,312 | 88,028,864 | 196,000,000 | 768 |
| 128m | 70,615,680 | 57,242,752 | 127,956,736 | 128 |
| 96m | 51,386,432 | 44,492,448 | 95,977,184 | 128 |
| 64m | 34,228,736 | 29,671,936 | 63,998,976 | 128 |

start/tiny_audio_codec.py 默认使用 128m、混合上采样、球面投影、0.05 输出增益。输入为 16 kHz 单声道。音频帧率 50 Hz，延迟一个 hop。冻结的 ChipLM 仅供训练使用。CausalAudioVAE() 保留 42M 旧版默认参数，可显式指定 preset="128m"。196m 预设使用 768 维潜变量，需显式指定 --model-size 196m，--model-size auto 不会自动选它。

从项目根目录启动。默认检查 start/ckpt/tiny_audio_codec/last.pt，存在时恢复模型、优化器、调度器、EMA 和负样本队列。--max-steps 表示累计目标步数。恢复会重新创建数据迭代器，不保证逐条复现上次未读的样本顺序。原始 42M 和 128M 不能直接互换权重。

```powershell
python start/train_audio.py --max-steps 50000
```

若要重新训练并允许在 CUDA 显存不足时自动改用 96m、64m，使用新目录。每档使用独立子目录重新初始化，续训时指向实际选中的子目录并保持原配置。

```powershell
python start/train_audio.py --model-size auto --ckpt-dir start/ckpt/fresh_audio
```

```python
from start.tiny_audio_codec import TinyAudioCodec
import torch

codec = TinyAudioCodec.from_checkpoint("start/ckpt/tiny_audio_codec/last.pt", device="cuda")
with torch.inference_mode():
    z = codec.encode(audio).latent
    waveform = codec.decode(z, target_length=audio.size(-1))
    state = codec.init_state(audio.size(0))
    chunks = [codec.forward_chunk(part, state) for part in audio.split(640, -1)]
```

## 旧版 42M 基础模型

这个文件夹用于研究“因果音频编码器 + 因果转置卷积解码器”的参数量分配，并给出一个**总参数恰好为 42,000,000（24M encoder + 18M decoder）**的可运行原型配置。原型用于参数预算与结构验证，模型内部复用 `codon.block` 的组件实现；训练提供 `train.py`（独立 PyTorch 循环）与 `train_pipeline.py`（接入 `codon.pipeline.audio.AudioAutoencoderPipeline`）两个脚本。

## 基础配置

### Encoder：24,000,000 参数

输入单声道波形 `[B, 1, T]`，输出连续 latent `[B, 96, ceil(T / 320)]`。

| 组件 | 配置 | 参数量 |
|---|---|---:|
| 因果卷积 stem | `1→32→96→192→320`，kernel=7，stride `(4,4,4,5)`，每层 SiLU + Channel LayerNorm | 105,052 |
| 窗口 Transformer | 14 层，`d_model=320`，5 heads（head_dim=64），SwiGLU hidden=1312，window=64（causal） | 23,762,560 |
| 输出层 | final LayerNorm(320) → Linear(320→96) → LayerNorm(96) | 132,388 |
| **合计** | | **24,000,000** |

说明：

- stem 每层参数：`kernel * in_ch * out_ch + out_ch + 2 * out_ch`（Conv bias + LN 的 weight/bias）。
- 每层 Transformer 参数：`4 d²`（无 bias 的 QKV + 输出投影）+ `3 d h`（无 bias SwiGLU）+ `4 d`（两个 LayerNorm）。
- 总步长 `4*4*4*5 = 320`，因此 16 kHz 音频对应约 50 Hz 的 latent 帧率。
- 本地因果注意力由 `codon.block.attention.mha.MultiHeadAttention` 提供（`is_causal=True`）；研究配置中的 `window_size=64` 表示包含当前 token 在内的 64 个 token，转换为 codon 接口的“最大索引距离”语义时传入 `window_size - 1 = 63`。

### Decoder：18,000,000 参数

输入 latent `[B, 96, T_latent]`，输出单声道波形 `[B, 1, T_latent * 320]`。

| 组件 | 配置 | 参数量 |
|---|---|---:|
| latent 投影 | `Linear(96→704)` + LayerNorm(704) | 69,040 |
| 上采样 stage ×4 | stride `(5,4,4,4)`；通道 `704→704→576→480→320`；ConvTranspose1d `k=2*s`，每级 LayerNorm | — |
| 因果残差块 | 每级数量 `(2,2,1,2)`，每个为 kernel=3 的因果 Conv1d + Channel LayerNorm + SiLU + 残差 | — |
| 最终输出卷积 | `Conv1d(320→1, k=7, bias=False)` | 2,240 |
| **合计** | | **18,000,000** |

关键约束与发现：

- **最终输出卷积必须无 bias**：若所有通道为 32 的倍数，decoder 参数量恒为 `1 (mod 32)`；而 42,000,000 是 32 的倍数，因此最后一个 Conv1d 必须 `bias=False`。
- 解码器使用 `ConvTranspose1d(k=2s, stride=s, padding=0)` 后截断末尾 `s` 个样本，等价于因果上采样块（无未来输入依赖），输出长度为 `T_latent * s` 的精确倍数。
- 自然配置（例如 `latent=128, dec0=1024, up=(768,512,256,128), res=(2,2,2,2)`）得到 18,074,112，超出 74,112；该研究用**解析公式定向求解**而不是盲目暴力搜索。
- 每个 ResidualBlock 参数为 `3c² + c`（Conv weight + bias）+ `2c`（LayerNorm）= `3c² + 3c`，与公式严格一致。

## 文件

- `params.py`：解析参数量公式、默认配置、`find_encoder_configs` / `find_decoder_configs` 搜索。
- `model.py`：基于 `codon.block` 组件的 PyTorch 原型实现（encoder / decoder / wrapper）。
- `train.py`：直接训练 `research.model.CausalAudioVAE` 的独立 PyTorch 训练脚本（不依赖 `codon.pipeline`）。
- `train_pipeline.py`：用 `codon.pipeline.audio.AudioAutoencoderPipeline` 训练 `research.model.CausalAudioVAE` 的脚本（优化器/调度器/EMA/检查点/进度条由 pipeline 提供）。
- `verify_params.py`：用真实 `nn.Module` 计数并做最小前向形状检查。
- `search_params.py`：打印精确配置与候选项。

## 组件复用（codon）

`model.py` 不再手写注意力/MLP/LayerNorm/卷积层，具体映射：

| 研究原型组件 | 使用的 codon 组件 |
|---|---|
| `ChannelLayerNorm` | `codon.block.norm.LayerNorm(channel_first=True)` |
| 编码器因果卷积 / 解码器残差卷积 / 最终输出卷积 | `codon.block.conv.CausalConv`（`dim=1, norm=None, activation=None, use_res=False, weight_norm=False`） |
| decoder 上采样 `ConvTranspose1d` | `codon.block.conv.CausalConvTranspose`（`kernel_size=2*stride`，自动裁剪尾部样本） |
| 上采样块 / 残差块 / Transformer 块 | `codon.block.vae` 中的 `CausalUpsampleBlock` / `CausalResidualBlock` / `CausalTransformerBlock` |
| VAE encoder / decoder | `codon.block.vae` 中的 `CausalAudioVAEEncoder` / `CausalAudioVAEDecoder`（及 `CausalAudioEncoderState` / `CausalAudioDecoderState`） |
| VAE 模型封装 | `codon.block.vae.CausalAudioVAE`（输出 `CausalAudioVAEOutput`，默认配置 / `count_parameters` 也在 `codon.block.vae`） |
| `CausalSelfAttention` | `codon.block.vae.CausalSelfAttention`（内部复用 `codon.block.attention.mha.MultiHeadAttention`） |
| `SwiGLUFFN` | `codon.block.vae.SwiGLUFFN`（内部复用 `codon.block.mlp.MLP.SwiGLU`） |
| Transformer/投影/输出层 | `codon.block.norm.LayerNorm`；激活函数来自 `codon.block.activation.get_activation('silu')` |
| 模型基类 | `codon.base.BasicModel` |

说明：正式库 `codon.block.conv` 已补充 `CausalConv` 的 stride/状态化 chunk 支持、`CausalConvTranspose` 以及配套的 `CausalConvState` / `CausalConvTransposeState`；VAE 专用上采样/残差块与因果 Transformer 块位于 `codon.block.vae`；研究的 encoder/decoder 全部使用这些官方组件，参数中不引入 weight norm 参数化（`weight_norm=False`），默认配置仍精确为 42,000,000 参数（`verify_params.py` 会同时断言参数量与组件类型）。

## 流式（chunk）推理

`CausalAudioVAE` 的 encoder / decoder 都支持携带状态直接按 chunk 运行，
也可以用 `CausalAudioVAE.init_state()` 管理整条流：

```python
import torch
from research import CausalAudioVAE

model = CausalAudioVAE().eval()
state = model.init_state(batch_size=1)

audio = torch.randn(1, 1, 16000)       # 16 kHz waveform
latent_parts = []
for start in range(0, audio.shape[-1], 1000):
    chunk = audio[..., start:start + 1000]
    latent_parts.append(model.encode_chunk(chunk, state.encoder))
latent = torch.cat(latent_parts, dim=-1)   # [1, 96, ceil(T / 320)]

wave_parts = []
for start in range(0, latent.shape[-1], 4):
    chunk = latent[..., start:start + 4]
    wave_parts.append(model.decode_chunk(chunk, state.decoder))
waveform = torch.cat(wave_parts, dim=-1)   # [1, 1, latent_T * 320]

# 或直接对音频 chunk 做 encode+decode（按总输出长度自行裁剪）
state.reset()
recon = model.forward_chunk(audio[..., :1000], state)
```

说明：

- 编码器使用 `codon.block.conv.CausalConvState` 保存卷积 history 与 stride
  相位，并使用 `codon.model.cache.KVLayerCache` 作为局部因果注意力的窗口化
  KV cache；解码器使用 `CausalConvTransposeState` 保存上采样 overlap 以及
  残差卷积 history。
- 任意输入切分（包括不按 hop=320 对齐的音频 chunk 或 1 帧的 latent chunk）
  拼接后的输出与整段 `encode` / `decode` / `forward` 数值等价（浮点误差内）。
  有些很小的音频 chunk 可能得到 0 个新 latent 帧，这是正常的。
- 流式等价性要求确定性层，请在 `eval()` 模式下使用；`state.reset()` 可重置
  到下一条序列，`state.to(device, dtype)` 可整体搬运状态。
- `forward_chunk` 输出长度为 `ceil(T/320) * 320`，显式截断到原长可用
  `recon[..., :T]` 或非流式接口的 `decode(..., target_length=T)`。

## 运行

```powershell
cd D:\Projects\codon-model
python research\verify_params.py
python research\search_params.py
```

`verify_params.py` 会断言：

```text
encoder == 24,000,000
decoder == 18,000,000
total   == 42,000,000
```

## 直接训练（`research/train.py`）

`research/train.py` 直接调用 `research.model.CausalAudioVAE.forward` 做
`waveform -> reconstruction -> L1/MSE` 训练，不经过 `codon.pipeline`。默认读取
`D:\Datasets\Wenet_Sub`，也可以用 `--data` 指定目录、`tar.gz` 归档或 manifest 数据根目录。
由于因果卷积，decoder 输出相对输入延迟一个 `hop_length`（320 样本），脚本用
`reconstruction[..., 320:]` 对齐 `audio[..., :-320]` 后再计算重建损失。

```powershell
# 默认配置：1000 步，micro-batch 4 × grad_accum 4（等效 batch 16），bf16 AMP
python research\train.py

# 指定数据和输出目录
python research\train.py --data D:\Datasets\Wenet_Sub `
    --output-dir research\checkpoints\direct `
    --max-steps 1000 --batch-size 4 --grad-accum 4 --save-every 250

# 从本脚本的检查点恢复（继续 step / optimizer / scheduler / scaler / RNG）
python research\train.py --resume research\checkpoints\direct\last.pt

# 只加载已有权重（例如之前 audio pipeline 训练出的检查点），优化器重新开始
python research\train.py --init-from research\checkpoints\wenet_causal_audio_vae\last.pt `
    --output-dir research\checkpoints\direct_from_pipeline
```

常用参数：

- 数据：`--sample-rate 16000 --duration 1.0 --random-crop/--no-random-crop`
- 训练：`--max-steps`、`--batch-size`（单次前向大小）、`--grad-accum`（累积次数，等效 batch = 两者乘积）、`--lr`、`--weight-decay`、`--warmup-steps`、`--min-lr-ratio`、`--grad-clip`
- 精度/设备：`--amp/--no-amp`、`--amp-dtype bf16|fp16`、`--device auto|cpu|cuda:0`
- 保存：`--output-dir`（默认 `research/checkpoints/direct`）、`--save-every 250`、`--keep-last 3`、`--log-every 10`
- 结构覆盖：`--encoder-config '{"num_layers":14}'`、`--decoder-config '{"final_bias":false}'`（JSON 覆盖默认配置）

保存文件：`last.pt`（最近一次）、`step_XXXXXXX.pt`（周期检查点，保留最近 `--keep-last` 个）、
`final.pt`（训练结束）以及中断时的 `interrupted.pt`。检查点格式包含模型、优化器、scheduler、
scaler、RNG 状态、step/epoch、当前配置和 loss；`--init-from` 也支持从 audio pipeline 的
`payload['model']` 读取权重。首次访问 `Wenet_Sub` 时数据集会自动解压两个 `tar.gz` 到
`.codon_cache`，需要预留数分钟和磁盘空间。

## Pipeline 训练（`research/train_pipeline.py`）

`research/train_pipeline.py` 把同一个 `research.model.CausalAudioVAE` 接入
`codon.pipeline.audio.AudioAutoencoderPipeline`：AdamW + warmup/cosine 调度、梯度累积与裁剪、
EMA、CUDA bf16 autocast、后台 batch prefetch、tqdm 进度条以及 pipeline 检查点（同时保存
`model`、optimizer、scheduler、EMA、metrics 和 callback 状态）全部由 `codon.pipeline` 提供。
研究模型返回张量，而 pipeline 需要输出对象，脚本中的 `PipelineCausalAudioVAE` 因此只重写了
`forward`（校验采样率、按 `hop_length` 补齐输入并在末尾截断回原长度）；参数、
`state_dict` 键和结构与 `research/train.py` 及 `codon.block.vae.CausalAudioVAE` 完全一致，
检查点可互换。默认**不限制训练步数**：不传 `--epochs` / `--max-steps` 时持续遍历数据直到
Ctrl+C 中断（pipeline 会把中断前状态写入 `interrupted.pt`）。学习率始终使用 linear warmup +
cosine 调度：调度总步数由 `--schedule-steps` 指定，未指定时取 `--max-steps`，否则取
`--epochs × steps_per_epoch`（两者都给取较小者），都没有时默认 100000 步（不对 42M 模型施加
过早的 cosine 衰减：对齐修复后它仍需数千步才能离开初始的静默平台，1000 步的调度会在学会之前
就把学习率降到 `min_lr_ratio × lr`），到该步数后保持 `min_lr_ratio × lr` 继续训练。其余默认：micro-batch 4 ×
grad_accum 4（等效 batch 16：pipeline 的 DataLoader 按完整的 16 样本 batch 取数，
`train_step` 内再切成 4 个 4 样本的前向/反向）、AdamW lr 3e-4、
L1 重建损失、bf16 autocast，额外默认开启 EMA。训练过程中每隔 `--sample-every`（默认 500）步，
脚本会把同一个固定音频片段的原始/重建音频和 log-mel 频谱对比图保存到
`<output-dir>/samples/step_XXXXXXXX/`。

```powershell
# 默认配置：不限制步数（Ctrl+C 停止），micro-batch 4 × grad_accum 4，输出到 research\checkpoints\pipeline
python research\train_pipeline.py

# 按 epoch 训练（--epochs 或 --max-steps 同时给出时先到者生效）
python research\train_pipeline.py --data D:\Datasets\Wenet_Sub `
    --output-dir research\checkpoints\pipeline `
    --epochs 10 --batch-size 4 --grad-accum 4 --save-every 250 --sample-every 500

# 只限制总优化步数
python research\train_pipeline.py --max-steps 5000

# 从 pipeline 检查点恢复（model / optimizer / scheduler / EMA / step / callback）
python research\train_pipeline.py --resume research\checkpoints\pipeline\last.pt

# 只加载已有权重（支持 research/train.py 的直接训练检查点或 pipeline 的 payload['model']）
python research\train_pipeline.py --init-from research\checkpoints\direct\last.pt `
    --output-dir research\checkpoints\pipeline_from_direct
```

常用参数：

- 数据：`--sample-rate 16000 --duration 1.0 --random-crop/--no-random-crop`、`--num-workers`、`--persistent-workers`、`--prefetch-factor`、`--prefetch-batches`
- 训练：`--epochs`（总 epoch 数，默认不限制）、`--max-steps`（总优化步数上限，默认不限制；只给 `--max-steps` 时按 `ceil(剩余步数 / steps_per_epoch)` 个 pass 训练到该步数）、`--steps-per-epoch`（默认 `ceil(len(dataset)/(batch_size × grad_accum))`）、`--batch-size`（单次前向 micro-batch）、`--grad-accum`（梯度累积次数，等效 batch = 两者乘积）、`--schedule-steps`（warmup+cosine 调度总步数，默认见上文；只影响学习率，不限制训练何时停止）、`--lr`、`--weight-decay`、`--warmup-steps`、`--min-lr-ratio`、`--grad-clip`、`--recon-loss l1|l2|mse`
- pipeline 特性：`--amp/--no-amp`（CUDA bf16 autocast，CPU 无效）、`--use-ema/--no-use-ema`、`--ema-decay`、`--eval-every N`（每 N 个 pass 在训练数据上评估 `loss/eval`、`snr/eval`）、`--compile`、`--no-progress`、`--prefetch-batches`
- 设备/日志/保存：`--device auto|cpu|cuda:0`、`--seed`、`--log-every 0`（默认关闭周期日志）、`--save-every 250`（`0` 仅关闭周期保存，结束时/中断时仍会写检查点）
- 音频样品：`--sample-every 500`（每 N 个优化步生成一次，`0` 关闭）、`--sample-index 0`（固定使用数据集中该索引的片段做对比，保证不同 step 之间可比）
- 结构覆盖：`--encoder-config '{"num_layers":14}'`、`--decoder-config '{"final_bias":false}'`（JSON 覆盖默认配置）

保存文件：`last.pt`（`--save-every` 周期滚动覆盖，由脚本内的 `QuietAutoCheckpoint` 异步写入，不打印保存提示）、
`final.pt`（训练结束）、`interrupted.pt`（Ctrl+C 中断）。检查点格式为 `codon.pipeline` 的
`__pipeline__: AudioAutoencoderPipeline`；`--resume` 需要这种 pipeline 格式，直接训练脚本的
检查点请用 `--init-from` 载入。给定 `--max-steps` 时由 `StopAtStep` callback 在达到该步数时
停止；只给 `--epochs` 时按 epoch 数停止。warmup + cosine 调度器的总步数优先取
`--schedule-steps`，否则取 `--max-steps` / `--epochs × steps_per_epoch`（两者都给出取较小者），
都没有时默认 100000；调度截止后学习率保持在 `min_lr_ratio × lr`。
训练期间控制台保持简洁：默认只有一行 tqdm 进度条（Loss/LR），不输出逐 step 日志和检查点保存提示；
给定 `--epochs` 或 `--max-steps` 时进度条总量是计划总步数；两者都不给（无限模式）时，脚本用扫描
训练集得到的 `steps_per_epoch` 作为进度条总量，每个 epoch 重置，描述中显示 `E{epoch}`，
postfix 额外显示全局 `Step`；
`--log-every N`（默认 `0` 关闭）时由 `StepLogger` 回调通过 `tqdm.write` 输出窗口平均指标，
`--no-progress` 可关闭进度条。
训练使用脚本内的 `ResearchAudioAutoencoderPipeline`：损失与 `evaluate` 的 `snr/eval` 都在
`reconstruction[..., hop_length:]` 与 `audio[..., :-hop_length]` 的对齐区间上计算，避免因果模型
的一个 hop 延迟把不可预测的当前采样误当成重建误差。

音频样品保存在 `<output-dir>/samples/step_XXXXXXXX/`：`original.wav`（原始片段）、
`reconstructed.wav`（模型重建，已左移一个 hop 与原始音频对齐）、`mel_comparison.png`（上下两栏的
Whisper 风格 log-mel 频谱对比，共用色标并标注步数与对齐区间上的重建 SNR）。采样时会临时切到 eval 模式与 EMA 权重（`--use-ema` 开启时），
推理后恢复训练状态；每次采样只通过 `tqdm.write` 打印一行 `[sample] step ...: SNR ... dB -> 目录`。
训练结束或 Ctrl+C 中断时若当前步尚未采样，会再补生成一次；依赖 `torchaudio` 和 `matplotlib`
（缺失时脚本启动即报错，可用 `--sample-every 0` 关闭该功能）。

## 备注

- 这是参数量研究原型，不是完整的 VAE 训练实现：尚未加入变分后验头、KL 正则或量化/语义约束（训练对接见上一节的 `train_pipeline.py`）。
- Encoder 当前使用局部因果注意力（window=64），未实现 RoPE；两者都不影响参数量。
- 输入长度不是 320 的倍数时，encoder 输出 `ceil(T/320)` 帧，decoder 给出 `ceil(T/320)*320` 个样本，目标长度可截断至原长度。
- 因果结构使 decoder 输出块 `j` 只能依赖输入块 `<= j`，因此输出块 `j` 对应输入块 `j-1`，整体延迟一个 `hop_length`（320 样本）。训练脚本（直接训练、pipeline、SNR 评估和频谱对比）统一比较 `reconstruction[..., 320:]` 与 `audio[..., :-320]`；样本里的 `reconstructed.wav` 已按同一偏移左移对齐。

## 重建损失与潜变量增强

两个训练入口均在延迟对齐后计算波形损失，并默认加上 0.1 倍的多分辨率频谱损失。FFT 长度为 256、512、1024，步长为窗口的四分之一。每种分辨率计算频谱收敛误差和 log1p 压缩幅度 L1，再对三个分辨率取平均。用 --spectral-weight 0 恢复纯波形训练。

可选参数 --sphere 将每帧投影到半径 sqrt(C) 的球面，保持与原 LayerNorm 接近的尺度。--sphere --latent-noise 0.05 在训练时沿随机切向旋转最多 0.05 弧度。评估关闭噪声。加载权重进行推理时需要沿用训练时的 sphere 设置。建议先固定数据和学习率，分别比较多损失、加投影、再加噪声的效果。

## WenetSpeech4TTS 与 ChipLM 对齐

两个入口都支持 --repa-weight，默认为 0。以下命令使用当前本地数据与冻结的 start/ckpt/chiplm-2048/final.pt，可用 --teacher 和 --tokenizer 指定其他兼容路径。

```powershell
python research/train_pipeline.py --data D:\Datasets\Wenet_Sub --output-dir research/checkpoints/hybrid --decoder-size base --upsample hybrid --output-gain 0.05 --sphere --latent-noise 0.05 --spectral-weight 0.03 --variance-weight 0.02 --repa-weight 0.01 --contrast-weight 0.005 --recon-only-steps 500 --ramp-steps 500 --lr 3e-5 --batch-size 1 --grad-accum 4 --num-workers 0 --max-steps 1000 --log-every 10 --sample-every 100
```

要求 AudioDataset 已将 WAV 解包到 .codon_cache/archives。首次扫描每个原始压缩包生成 .codon_cache/*.transcripts.json，替换同名压缩包后需要清理对应缓存。按分片和文件名核对正文 ID，只保留汉字与时间区间一一对应的样本。随机选一个字作为裁剪中心，取完整落在片段中的文字。关闭随机裁剪时取首字作为中心。无完整文字的片段仅训练重建。

旧版 42m 配置及其 wide 变体的参数上限为 50,000,000，新预设按各自的档位检查上限。冻结的外部教师不参与推理，不计入此预算。--decoder-size base 使用 18M 解码器，--decoder-size wide 将前两级加宽为 896 和 672，解码器共 25,597,152 个参数。加上编码器和 96→768 投影头，两版分别为 42,073,728 和 49,670,880 个参数。

--upsample hybrid 保留首级转置卷积，后三级采用最近邻插值和因果卷积。nearest 对四级都使用插值，transpose 保留原结构。推理和续训请沿用训练时的 decoder-size、upsample、sphere 和 output-gain。仅推理可去掉 repa_head.weight。模型参数和训练选项分别保存在 pipeline 的 payload.model 和 payload.research_args 中。含教师的训练检查点另含负样本文本和向量，分享推理模型时只导出音频权重和必要配置。

示例前 500 步仅训练波形和多分辨率频谱重建，之后 500 步线性增加噪声、时间维方差惩罚、余弦损失和对比损失。时间标准差目标下限为 0.5。ChipLM 默认使用最后一层，可用 --teacher-layer 指定从 1 开始的层号。对文本向量减去固定校准均值，在 64 条转写的滚动队列中按文本去重，以温度 0.1 做音频到文本的交叉熵。两种入口均记录加权辅助损失，直接训练日志使用最后一个微批次。验证仅评估重建。

## 说话人参考编码与条件解码

[SpeakerEmbedder](speaker.py) 使用 16 kHz 单声道波形，默认输出 192 维单位向量。参考片段建议从 2～5 秒开始尝试。变长批次用 lengths 传入右侧补零前的采样点数。参考编码需要完整片段，音频解码可流式运行。默认使用 torchaudio 的 80 维 Log-Mel、三层扩张 TDNN、通道门控和逐通道注意力统计池化。

先按训练参数构建并加载原 research.CausalAudioVAE，再包装为 SpeakerAudioVAE。以下假定 vae、reference、audio 已位于同一设备，且音频为 [B,1,T]。

```python
from research import SpeakerAudioVAE

model = SpeakerAudioVAE(vae)
speaker = model.embedder(reference)
reconstruction = model(audio, speaker)
```

同一说话人的另一段录音适合作为 reference。现有 Wenet 文本和时间戳不能单独证明说话人身份。当前未建立说话人标签或配对训练集。四级 AdaLN 的仿射投影初始为零，可复现加载的基础模型输出。首步重建梯度只更新条件投影和未冻结的音频参数，投影权重离开零后，重建梯度才能传至说话人编码器。可以单独训练说话人编码器，或加入有可靠标签的身份损失。

```python
import torch

model.eval()
with torch.inference_mode():
    speaker = model.embedder(reference)
    state = model.vae.init_state(audio.size(0))
    chunks = [model.forward_chunk(chunk, speaker, state) for chunk in audio.split(640, -1)]
    waveform = torch.cat(chunks, -1)[..., :audio.size(-1)]
```

每个新会话重新创建 state。输出与已有 VAE 同样需要考虑一帧延迟，训练对齐请使用 align_reconstruction。基础版含说话人编码器和条件投影共 44,534,976 个参数，保留 REPA 头时为 44,608,704。当前 wide 版加上这些模块会超过 50M，包装器会报错。

## Tiny Image VAE

[TinyImageVAE](image_vae.py) 独立于音频模型，共 26,243,523 个参数。输入是范围 [-1,1] 的 RGB 张量，空间压缩倍率为 16。编码器和解码器各有 4 个双向局部注意力块，窗口为 8×8。图像边缘自动补齐，解码端使用双线性插值加卷积并裁回原尺寸。训练时默认采样，eval 模式默认使用后验均值。

```python
from research import TinyImageVAE
import torch.nn.functional as F

model = TinyImageVAE().to(images.device)
recon, posterior = model(images)
loss = F.l1_loss(recon, images) + 1e-4 * posterior.kl()
loss.backward()
```

这里的 KL 是所有潜变量元素的平均值，权重仅为示例。单独调用 model.encode(images).mean 得到连续特征。256×256 输入对应 [B,32,16,16]，通过 flatten(2).transpose(1,2) 可转为 256 个 32 维向量。非 16 整数倍的图片单独解码时需传入 model.decode(z, output_size=images.shape[-2:])。

## 说话人弱监督试验

在仓库根目录执行以下命令，输出目录须为新目录。要求分片 2、3 已生成完整 WAV 缓存。脚本只训练参考编码器和四级 AdaLN，基础模型使用已冻结的 EMA 权重。

```powershell
python -m research.train_speaker --backbone research/checkpoints/hybrid/last.pt --output research/checkpoints/speaker_run_02 --steps 100
```

每个批次从分片 2 抽取 8 条录音，每条随机选取 2 秒参考和 1 秒目标，间隔 100 ms。使用双向对比损失，另取批内一对计算波形与频谱损失。分片 3 用于对比无条件、匹配参考及循环错配参考。pair_top1 是目标检索同一录音参考片段的命中率，pair_gap 是正确与错误配对的平均余弦相似度之差。录音可能包含多人，同一人也可能出现在不同录音中，不能把这些指标当成身份识别准确率。

speaker.pt 只保存新增模块和基础权重的来源信息。加载时需要显式提供同一份基础检查点。首次试验已保留该文件的副本。

```python
from pathlib import Path
from research.train_speaker import load_pilot

folder = Path("research/checkpoints/speaker_pilot")
model = load_pilot(folder / "hybrid_step_24750.pt", folder / "speaker.pt", "cuda")
```

## 用 ImageAutoencoderPipeline 训练 Tiny Image VAE

在仓库根目录运行。需要 PyTorch、PyArrow、NumPy 和 Pillow。train_image.py 使用 codon.pipeline.image.ImageAutoencoderPipeline，默认不启用判别器、感知网络和 EMA。--ema 可开启滑动平均并使用 EMA 做验证，续训时保持该开关一致。脚本读取 data 下的 Parquet 内嵌图片，训练集按 8 个行组混洗，随机裁剪和水平翻转。固定验证样本按行号等距取样并做中心裁剪。test 分片不会用于选模型。

```powershell
python research/train_image.py --data D:\Datasets\mini_image --output research/checkpoints/image_new --size 256 --batch-size 1 --grad-accum 4 --steps 20000
```

支持 BF16 的 CUDA 设备自动启用混合精度。损失包含像素 L1、边缘差分 L1、四倍降采样 L1 和逐渐增加的 KL。默认每 500 步及本次最后一步计算固定验证样本的平均 PSNR，保存左原图右重建的 PNG 和 validation.jsonl。best.pt 只含验证分数最高的模型及步数等信息，last.pt 是 Pipeline 检查点，含模型、优化器、调度器、随机状态和数据游标。--batch-size 为单个微批次大小，乘以 --grad-accum 得到实际每步处理的图片数。可用 --stop-at 500 在不改变 20,000 步调度计划的情况下提前保存并结束。Ctrl+C 产生 interrupted.pt。--resume 用于本脚本的 Pipeline 检查点。旧版独立脚本的 last.pt 或 best.pt 请使用 --init-from 初始化权重并指定新输出目录，优化器和步数会重新开始。

从本地 image 目录的第 500 步继续训练：

```powershell
python research/train_image.py --data D:\Datasets\mini_image --output research/checkpoints/image --resume research/checkpoints/image/last.pt --steps 20000 --eval-every 100
```

## Audio VAE 重建微调

从冻结保存的第 24750 步 EMA 快照构建基础模型，移除语义头，联合微调编码器和解码器。保留球面投影及混合因果上采样，关闭噪声和语义辅助目标。训练使用 Wenet 分片 0、1、2，按片段 RMS 归一化重建误差，叠加波形 L1 和多分辨率频谱误差。

```powershell
python research/finetune_audio.py --output research/checkpoints/audio_new_run --steps 600 --eval-every 100 --spectral-weight 0.85
```

每次使用新输出目录。分片 3 的 48 条固定语音用于选模型，另外 128 条复用先前说话人试验的对照样本，二者按文件排除重叠。候选权重 candidate.pt 按验证 SNR 减去 15 倍频谱误差排序。best.pt 要求验证频谱误差不高于原模型，并在满足条件的权重中选取 SNR 超过基线的最高者。未达到条件时 best_step 为 0，after.wav 使用原模型。试听 WAV 顺次拼接前四条对齐后的测试片段。微调文件只保存 EMA 和配置，不包含优化器状态，适合推理或新一轮微调。

```python
import torch
from research.train_speaker import load_backbone
from research.model import align_reconstruction

vae, step = load_backbone("research/checkpoints/audio_refined/best.pt", "cuda")
with torch.inference_mode():
    prediction, target = align_reconstruction(vae(audio), audio, vae.hop_length)
```
