import torch
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Set, Tuple


def build_lm_optimizers(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    table_lr: Optional[float] = None,
    table_weight_decay: float = 0.0,
    distributed_optimizer: bool = False,
    grad_clip_norm: Optional[float] = None,
    optimizer_fused: Optional[bool] = None,
):
    """Build optimizers for a language model that may carry Engram tables.

    Engram N-gram tables are huge sparse tables (5B+ parameters) and must be split off into
    ``RowSparseAdam`` + ``sparse_grad``; the remaining dense params use fused AdamW (on CUDA).

    Returns:
        ``(optimizers, table_param_ids)``: ``optimizers`` maps name -> optimizer
        (``main`` / optional ``ep_experts`` / optional ``engram_tables``);
        ``table_param_ids`` lets gradient clipping exclude tables (sparse
        gradients cannot enter ``clip_grad_norm_``).

    With ``distributed_optimizer=True`` the dense ``main`` optimizer is wrapped
    in a ``ZeroRedundancyOptimizer`` (ZeRO-1); routed EP experts and Engram
    tables keep their own optimizers.
    """
    from codon.block.engram import Engram
    from codon.optim import RowSparseAdam, build_adamw

    table_ids: Set[int] = set()
    table_params: List[torch.Tensor] = []
    table_modules = []
    for _, module in model.named_modules():
        if not isinstance(module, Engram):
            continue
        tables = module.tables
        table_ids.add(id(tables))
        if tables.requires_grad:
            table_params.append(tables)
            table_modules.append(module)

    from codon.pipeline.parallel import (
        ep_expert_param_ids, require_distributed, wrap_zero)
    ep_ids = ep_expert_param_ids(model)
    dense = [p for p in model.parameters()
             if p.requires_grad and id(p) not in table_ids
             and id(p) not in ep_ids]
    ep_params = [p for p in model.parameters()
                 if p.requires_grad and id(p) in ep_ids]
    optimizers: Dict[str, torch.optim.Optimizer] = {}
    if dense:
        optimizers['main'] = build_adamw(
            [{'params': dense, 'weight_decay': weight_decay}],
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            fused=optimizer_fused,
        )
    if ep_params:
        # routed experts are rank-local shards under EP: never ZeRO-shard them
        optimizers['ep_experts'] = build_adamw(
            [{'params': ep_params, 'weight_decay': weight_decay}],
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            fused=optimizer_fused,
        )
    if table_params:
        for module in table_modules:
            module.config.sparse_grad = True
        optimizers['engram_tables'] = RowSparseAdam(
            table_params,
            lr=table_lr if table_lr is not None else lr * 5.0,
            betas=betas, eps=eps, weight_decay=table_weight_decay,
        )
    if not optimizers:
        raise RuntimeError('No trainable parameters: the model is frozen and has no Engram tables.')
    if distributed_optimizer:
        require_distributed()
        if 'main' in optimizers:
            optimizers['main'] = wrap_zero(
                optimizers['main'], grad_clip_norm=grad_clip_norm)
    return optimizers, table_ids


def token_logprobs(
    logits: torch.Tensor,          # [B, T, V]
    labels: torch.Tensor,          # [B, T], -100 for masked positions
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per-token log-probs of labels under logits (causal shift).

    Returns:
        logprobs: [B, T-1] — log π(y_t | y_{<t}), masked positions = 0
        mask:     [B, T-1] — 1.0 for valid (label != -100) positions
    """
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    mask = (shifted_labels != -100).float()
    safe = shifted_labels.clamp(min=0)
    lp = F.log_softmax(shifted_logits.float(), dim=-1)
    lp = lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return lp * mask, mask


def sequence_logprob(
    logits: torch.Tensor, labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Summed sequence log-probs. Returns (seq_lp [B], mask, token_lp [B,T-1])."""
    tok_lp, mask = token_logprobs(logits, labels)
    return tok_lp.sum(dim=-1), mask, tok_lp


def rl_state_payload(pipeline) -> Dict[str, Any]:
    """Checkpoint payload shared by DPO / GRPO.

    NOTE: reference model intentionally NOT saved — it is defined as the
    initial policy (or an explicitly provided frozen model), so it is rebuilt
    at ``setup()`` and must never absorb trained weights.
    """
    payload = {
        'model': pipeline.model.state_dict(),
        # save main (dense) + optional ep_experts / engram_tables
        'optimizers': {name: opt.state_dict() for name, opt in pipeline._optimizers.items()},
        'optimizer': pipeline.optimizer.state_dict(),
    }
    if getattr(pipeline.config, 'distributed_optimizer', False):
        from codon.pipeline.parallel import distributed_rank_world
        payload['optimizer_world_size'] = distributed_rank_world()[1]
    return payload


def rl_load_state_payload(pipeline, payload: Dict[str, Any]) -> None:
    """Resume logic shared by DPO / GRPO (setup-on-demand + ordering guarantees).

    ``load_checkpoint`` may arrive before ``setup()`` (the base ``train()`` restores first, then
    calls setup). Order matters: ``setup()`` deep-copies the reference model from the **initial** policy,
    so it must happen before training weights land in ``self.model``; otherwise the KL
    anchor drifts after resume.
    """
    if not pipeline._setup_done:
        pipeline.setup()
    pipeline.model.load_state_dict(payload['model'])
    optimizers = payload.get('optimizers')
    if optimizers is not None:
        for opt in pipeline._optimizers.values():
            if hasattr(opt, 'sync_from_params'):
                opt.sync_from_params()
        for name, state in optimizers.items():
            if name in pipeline._optimizers:
                pipeline._optimizers[name].load_state_dict(state)
    elif payload.get('optimizer') is not None:
        if hasattr(pipeline.optimizer, 'sync_from_params'):
            pipeline.optimizer.sync_from_params()
        pipeline.optimizer.load_state_dict(payload['optimizer'])


def shard_batches(dataset, batch_size: int, shuffle: bool = True,
                  pad: bool = True):
    '''Yield rank-local batches of ``dataset`` (all ranks shuffle identically).

    The shuffle uses the global ``random`` state so ranks seeded identically
    produce the same permutation; each rank then owns every ``world_size``-th
    sample and forms local batches of ``batch_size``. ``pad=True`` cycles a
    rank's own samples up to ``ceil(len(dataset) / world_size)`` items so all
    ranks execute the same number of steps (required when collectives such as
    ZeRO / EP all-to-all run inside a step).
    '''
    import random
    from codon.distributed import rank_world, shard_by_rank
    rank, world = rank_world()
    while True:
        data = list(dataset)
        if shuffle:
            random.shuffle(data)
        local = shard_by_rank(data, rank, world, pad=pad)
        yield [local[i:i + batch_size] for i in range(0, len(local), batch_size)]
