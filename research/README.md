# 因果音频 VAE 参数量研究（42M 精确预算）

这个文件夹用于研究“因果音频编码器 + 因果转置卷积解码器”的参数量分配，并给出一个**总参数恰好为 42,000,000（24M encoder + 18M decoder）**的可运行原型配置。原型独立于 `codon` 的训练管线，仅用于参数预算与结构验证；模型内部复用 `codon.block` 的组件实现。

## 最终配置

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

## 备注

- 这是参数量研究原型，不是完整的 VAE 训练实现：尚未加入变分后验头、KL 正则、量化/语义约束或与训练管线的对接。
- Encoder 当前使用局部因果注意力（window=64），未实现 RoPE；两者都不影响参数量。
- 输入长度不是 320 的倍数时，encoder 输出 `ceil(T/320)` 帧，decoder 给出 `ceil(T/320)*320` 个样本，目标长度可截断至原长度。
