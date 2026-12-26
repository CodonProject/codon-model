# Decode CUDA Graph

`codon/exp/decode_graph.py` 的 `DecodeGraph`：把**逐 token decode 的前向**捕获成 CUDA Graph，
按位置惰性建图、之后纯 `replay`。

## 为什么

decode 时 `L = 1`，一层 KDA 的真实 FLOPs 只有几微秒，实测 eager **1451.8 µs/层**，
其中 93% 以上是 kernel launch 与 python 派发。同一个前向 capture 成 graph 后
**106.9 µs/层（13.58×）**。

## 能进 graph 的三个前提

1. **cache 定形**：KDA / GDN 的递归状态（`state` + `conv_state` 3 元组）本来就是定长张量；
   GQA 的 `KVLayerCache` 必须先用 `enable_static_window(capacity)` 切成固定窗口 ——
   之后 `k` / `v` 返回**整段容量**视图（形状不随步数变化），无效位置由
   `attention_mask()` 生成的加法掩码屏蔽。超容量写入会抛
   `RuntimeError: static KV window overflow`。
2. **前向里没有 D2H 同步、没有数据相关形状**：
   - MoE 的 decode 走定形派发 `_routed_forward_dense`（全专家在全部 token 上算一遍再
     `einsum` 组合），不出现 `argsort` / `bincount` / `.tolist()`；
     只有 `not training and x_flat.shape[0] <= _dense_dispatch_tokens`（默认 8）时才走它，
     更大的 batch 仍用 sorted bucketing（有同步，不能 capture）。
   - `apply_attention` 判断「0/1 掩码还是加法掩码」时要读张量值（D2H），capture 期间非法；
     固定窗口 decode 的掩码由 cache 生成，直接传 `additive_mask=True` 跳过该判别。
3. **只在推理用**：capture 时权重与 cache 内容都是写死的，训练请走 eager。

## 用法

```python
from codon.exp.decode_graph import DecodeGraph

caches = model.alloc_cache()
graph = DecodeGraph(model, caches, warmup=1)      # 每位置一张图

out = model(prompt_hidden, past_key_values=caches)   # prefill 照常 eager
for pos in range(prompt_len, prompt_len + max_new_tokens):
    x = embed(next_token)
    logits = graph.step(x, start_pos=pos)             # 首次该位置会建图，之后 replay
```

`step()` 内部：`set_length(pos)` → 建图（首次）→ `x.copy_(新输入)` → `replay()`。
建图时会先快照全部 cache 张量、预热 `warmup` 次、再从快照回滚后 capture ——
因为预热与 capture 本身都会推进 cache，不回滚的话图里读到的是预热后的状态。

## 实测

`HyperStack`（每 block = 3×KDA + 1×GQA，HC 4 流，MoE FFN），bf16，`B=1`，prefill 8，
每 token 一次前向，取多轮最小值（本机 RTX 5070 Laptop 8 GB）：

| 子层数 | 参数 | eager (ms/token) | graph replay (ms/token) | 加速 | 峰值显存 |
|---|---|---|---|---|---|
| 8 | 328.3M | 30.118 | **3.998** | **7.53×** | 1254.5 MB |
| 12 | 511.4M | 42.761 | **6.194** | **6.90×** | 1952.8 MB |
| 16 | 694.4M | 50.277 | **8.386** | **6.00×** | 2651.1 MB |
| 20 | 877.5M | 58.077 | **12.234** | **4.75×** | 3349.5 MB |

复现：`python -X utf8 dev/scratch_graph_bench.py --blocks 5 --steps 8 --iters 3`
（`--mode eager|graph|all` 可只测一侧）。

## 限制

- **每个位置一张图**：图数 = 生成长度，capture 成本按位置线性增长（首次遇到某位置时几十 ms）。
  想省显存可以设 `share_pool=True` 让所有图共用一段 pool，但本机（Windows/WDDM，8 GB）
  在 12 子层以上会偶发 `cudaErrorIllegalAddress`，因此默认 `False`。
- **显存**：graph-private 池随位置数与中间张量增长，20 子层 + 16 位置在 8 GB 卡上会触顶。
- **固定窗口**：`enable_static_window(capacity)` 之后不能超过该容量；`capacity` 应按
  `prompt_len + max_new_tokens` 预留。固定窗口模式不做滑窗裁剪（缓冲区定形），
  窗口与无效位置都由掩码处理；动态 KV cache 才会按滑窗裁剪。
- **数值**：与 eager 逐位一致（0.0 diff），`test/test_decode_graph.py` 覆盖
  （静态窗口 vs 增长窗口、溢出报错、掩码屏蔽、graph replay vs eager）。
