'''
decode（逐 token）前向的 CUDA Graph 封装。

为什么需要：L=1 时一个 KDA 子层 eager 约 1.56 ms，而其中真正的 FLOPs 只有几微秒
——93% 以上是 kernel launch / python 派发。实测同一个子层 capture 成 CUDA Graph 后
每步 0.10 ms（**15.5×**）。

能进 graph 的前提（缺一不可）：

1. **cache 定形**：KDA/GDN 的递归状态（`state` + `conv_state`）本来就是定长张量；
   GQA/KV 缓存必须先用 `KVLayerCache.enable_static_window()` 切成固定窗口
   （`k/v` 返回整段容量视图，无效位置由加法掩码屏蔽）；
2. **前向里没有 D2H 同步、没有数据相关形状**：MoE 的 decode 路径已改成定形派发
   （`MoE._routed_forward_single`，无 `argsort`/`bincount`/`.tolist()`）；
3. **只在推理用**：capture 时权重被冻结，训练请走 eager。

用法::

    caches = model.alloc_cache()
    graph = DecodeGraph(model, caches)
    graph.prefill(prompt_hidden_states)              # eager，正常 prefill
    for pos in range(prompt_len, prompt_len + n):
        ref = model(hidden_states=x_t, past_key_values=caches, embedding_start=pos)  # 不要这样用
        out = graph.step(x_t, start_pos=pos)                                        # 用这个
'''
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import torch


def _tensor_slots(cache: Any):
    '''列出 cache 对象里可直接 clone/copy_ 的张量槽位（含 list/tuple 元素）。'''
    slots = []
    for name, value in vars(cache).items():
        if isinstance(value, torch.Tensor):
            slots.append((cache, name, None, value))
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    slots.append((cache, name, i, item))
    return slots


def _snapshot(caches) -> List[Tuple[Any, str, Optional[int], torch.Tensor]]:
    snap = []
    for block in caches:
        for cache in block:
            for owner, name, idx, tensor in _tensor_slots(cache):
                snap.append((owner, name, idx, tensor.detach().clone()))
    return snap


def _restore(snap) -> None:
    for owner, name, idx, saved in snap:
        current = getattr(owner, name)
        target = current if idx is None else current[idx]
        if target.shape == saved.shape:
            target.copy_(saved)


class DecodeGraph:
    '''
    按 `(起始位置, 输入形状)` 惰性 capture 的单 token 前向图。

    Args:
        model: 带 KV cache 的模型（`HyperStack` 等），签名需接受
            `hidden_states` / `past_key_values` / `embedding_start`。
        caches: 与 `model.alloc_cache()` 同形状的 cache 列表；`KVLayerCache`
            需要先 `enable_static_window()`。
        warmup: capture 前的预热次数（让分配器把块准备好）。

    Notes:
        capture 前的若干次预热会推进 cache 状态，因此建图时会对 cache 做快照、
        建图后用 `copy_` 原地还原（保持张量对象身份，图里引用的是同一批缓冲）。
    '''

    def __init__(
        self,
        model: torch.nn.Module,
        caches,
        warmup: int = 2,
        share_pool: bool = False,
    ):
        self.model = model
        self.caches = caches
        self.warmup = max(1, int(warmup))
        self._graphs: Dict[Tuple[int, Tuple[int, ...]], torch.cuda.CUDAGraph] = {}
        self._inputs: Dict[Tuple[int, Tuple[int, ...]], torch.Tensor] = {}
        self._outputs: Dict[Tuple[int, Tuple[int, ...]], Any] = {}
        # 每位置一张图；共享同一 pool 时所有图复用同一段显存，显存不随图数线性增长。
        self._pool = torch.cuda.graph_pool_handle() if share_pool else None
        self._prepare_static_buffers()

    def _prepare_static_buffers(self) -> None:
        '''在 capture 之前把静态掩码等惰性缓冲建好（图内的分配会进 graph pool）。'''
        for block in self.caches:
            for cache in block:
                if getattr(cache, 'is_static', False):
                    mask_fn = getattr(cache, 'attention_mask', None)
                    if mask_fn is not None and int(getattr(cache, 'capacity', 0)) > 0:
                        mask_fn()

    # ---- cache 位置 ----
    def _set_position(self, start_pos: int) -> None:
        for block in self.caches:
            for cache in block:
                setter = getattr(cache, 'set_length', None)
                if setter is not None:
                    setter(start_pos)

    def _run(self, x: torch.Tensor, start_pos: int):
        return self.model(
            hidden_states=x,
            past_key_values=self.caches,
            embedding_start=start_pos,
        )

    # ---- 建图 ----
    @torch.no_grad()
    def _capture(self, key, hidden_states: torch.Tensor, start_pos: int) -> None:
        self._set_position(start_pos)
        x = hidden_states.detach().clone().contiguous()
        snap = _snapshot(self.caches)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(self.warmup):
                self._run(x, start_pos)
        torch.cuda.current_stream().wait_stream(stream)

        # 预热把 cache 推进了 warmup 步；建图必须从目标状态开始，否则图里读的是预热后的
        # 状态（写死的写入偏移也会错）。
        self._set_position(start_pos)
        _restore(snap)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            out = self._run(x, start_pos)

        # 建图期间正常执行了一次前向，写出的新张量成了 cache 的新属性；回滚它们，
        # 让 replay 从目标状态重新算一遍（图里引用的是同一批缓冲地址）。
        _restore(snap)
        self._set_position(start_pos)
        graph.replay()

        self._graphs[key] = graph
        self._inputs[key] = x
        self._outputs[key] = out

    # ---- 对外 ----
    @torch.no_grad()
    def step(self, hidden_states: torch.Tensor, start_pos: int):
        '''执行一步 decode（首次遇到该位置时建图），返回该步输出。'''
        key = (int(start_pos), tuple(hidden_states.shape))
        self._set_position(start_pos)
        if key not in self._graphs:
            self._capture(key, hidden_states, start_pos)
        x = self._inputs[key]
        if x.data_ptr() != hidden_states.data_ptr():
            x.copy_(hidden_states)
        self._graphs[key].replay()
        return self._outputs[key]

    def __len__(self) -> int:
        return len(self._graphs)
