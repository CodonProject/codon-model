r"""ZeRO-1 style distributed optimizer.

Shards optimizer state across the ranks of a process group while keeping the
model's parameters replicated (data parallel).  Two sharding modes cover the
two kinds of optimizer used in the training stack:

- ``'element'`` (default): every parameter group is flattened, padded to a
  multiple of the world size and split into equal shards.  Each rank owns one
  shard of the flat parameter and its optimizer state.  Gradients are summed
  (and optionally averaged) with ``reduce_scatter``; after the local optimizer
  step the shards are all-gathered and copied back into the full parameters.
  This works for element-wise optimizers such as AdamW/SGD.
- ``'param'``: whole parameters are assigned to ranks (greedy by size).  Every
  rank all-reduces the full gradients (so global gradient clipping stays
  exact), each rank updates only the parameters it owns and then broadcasts
  them to the other ranks.  Required for optimizers that depend on parameter
  shapes (e.g. Muon's Newton-Schulz orthogonalisation).

The wrapper is a ``torch.optim.Optimizer`` subclass so LR schedulers can be
constructed directly on it.  Only a freshly constructed template optimizer
(empty state) may be wrapped.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
from torch.optim import Optimizer

__all__ = ['ZeroRedundancyOptimizer']


def _is_dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _clone_state(value):
    '''Recursively clone tensors in an optimizer state dict.'''
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: _clone_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_state(v) for v in value)
    return value


class ZeroRedundancyOptimizer(Optimizer):
    '''Shard optimizer state across the ranks of ``group`` (ZeRO-1).'''

    def __init__(
        self,
        optimizer: Optimizer,
        group=None,
        shard_mode: str = 'element',
        average: bool = True,
        grad_clip_norm: Optional[float] = None,
    ) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError(
                f'ZeroRedundancyOptimizer expects a torch.optim.Optimizer, got {type(optimizer).__name__}'
            )
        if shard_mode not in ('element', 'param'):
            raise ValueError(f"shard_mode must be 'element' or 'param', got {shard_mode!r}")
        if len(optimizer.state) > 0:
            raise ValueError(
                'ZeroRedundancyOptimizer must wrap a freshly constructed optimizer (empty state)'
            )
        if grad_clip_norm is not None and grad_clip_norm < 0:
            raise ValueError('grad_clip_norm must be non-negative or None')

        self._shard_mode = shard_mode
        self._average = bool(average)
        self._grad_clip_norm = (
            float(grad_clip_norm)
            if grad_clip_norm is not None and grad_clip_norm > 0
            else None
        )
        self._template = optimizer

        all_params = [p for g in optimizer.param_groups for p in g['params']]
        if not all_params:
            raise ValueError('ZeroRedundancyOptimizer received an optimizer with no parameters')
        # Keep the full (unsharded) parameter list accessible so wrappers such
        # as JointOptimizer can validate that parameters are unchanged even
        # when ``param_groups`` delegate to shadow/sharded parameters.
        self._original_params = list(all_params)

        # Optimizer.__init__ gives us the expected attributes (state, etc.) and
        # satisfies isinstance checks inside torch LR schedulers.  The actual
        # parameter groups/state are delegated to the inner optimizer below.
        super().__init__(all_params, dict(getattr(optimizer, 'defaults', {})))

        if _is_dist_ready():
            self.group = group if group is not None else dist.group.WORLD
            self._world_size = dist.get_world_size(self.group)
            self._rank = dist.get_rank(self.group)
        else:
            self.group = None
            self._world_size = 1
            self._rank = 0
        self._distributed = self._world_size > 1

        if not self._distributed:
            self._inner = optimizer
            self._groups = None
            self._entries = None
            self._owner_of = None
        elif shard_mode == 'element':
            self._build_element(optimizer)
        else:
            self._build_param(optimizer)

        # Delegate param_groups/defaults/state to the inner optimizer so LR
        # schedulers and code that inspects optimizer.state see the real state.
        self.param_groups = self._inner.param_groups
        self.defaults = self._inner.defaults
        self.state = self._inner.state

    @property
    def managed_params(self):
        '''Original (full, unsharded) parameters managed by this optimizer.'''
        return list(self._original_params)

    # ------------------------------------------------------------------ build
    def _build_element(self, template: Optimizer) -> None:
        world = self._world_size
        rank = self._rank
        inner_groups = []
        groups = []
        for g in template.param_groups:
            params = list(g['params'])
            hyper = {k: v for k, v in g.items() if k != 'params'}
            if not params:
                groups.append({
                    'params': [], 'numel': 0, 'chunk': 0, 'padded_numel': 0,
                    'shard': None, 'offsets': [], 'dtype': None, 'device': None,
                })
                inner_groups.append({**hyper, 'params': []})
                continue
            dtypes = {p.dtype for p in params}
            devices = {p.device for p in params}
            if len(dtypes) != 1 or len(devices) != 1:
                raise ValueError(
                    'element sharding requires all parameters in one param group '
                    'to share dtype and device'
                )
            dtype = next(iter(dtypes))
            device = next(iter(devices))
            flat = torch.cat([p.detach().reshape(-1).clone() for p in params])
            numel = flat.numel()
            if numel == 0:
                groups.append({
                    'params': params, 'numel': 0, 'chunk': 0, 'padded_numel': 0,
                    'shard': None,
                    'offsets': [(i, p.numel()) for i, p in enumerate(params)],
                    'dtype': dtype, 'device': device,
                })
                inner_groups.append({**hyper, 'params': []})
                continue
            chunk = (numel + world - 1) // world
            padded = chunk * world
            start = rank * chunk
            piece = flat[start:start + chunk].clone()
            if piece.numel() < chunk:
                piece = torch.cat([
                    piece,
                    torch.zeros(chunk - piece.numel(), dtype=dtype, device=device),
                ])
            shard = torch.nn.Parameter(piece, requires_grad=True)
            offsets = []
            pos = 0
            for p in params:
                n = p.numel()
                offsets.append((pos, n))
                pos += n
            groups.append({
                'params': params, 'numel': numel, 'chunk': chunk,
                'padded_numel': padded, 'shard': shard, 'offsets': offsets,
                'dtype': dtype, 'device': device,
            })
            inner_groups.append({**hyper, 'params': [shard]})
        self._groups = groups
        self._inner = type(template)(inner_groups)

    def _build_param(self, template: Optimizer) -> None:
        entries = []
        for gi, g in enumerate(template.param_groups):
            for p in g['params']:
                entries.append((gi, p))
        world = self._world_size
        loads = [0] * world
        owner_of = {}
        # Greedy assignment of whole parameters, largest first.  Sorting keys
        # include the index for deterministic tie-breaking across ranks.
        for idx in sorted(range(len(entries)), key=lambda i: (-entries[i][1].numel(), i)):
            p = entries[idx][1]
            owner = min(range(world), key=lambda r: (loads[r], r))
            loads[owner] += p.numel()
            owner_of[idx] = owner
        inner_groups = []
        owned_any = False
        for gi, g in enumerate(template.param_groups):
            hyper = {k: v for k, v in g.items() if k != 'params'}
            owned = [entries[idx][1] for idx in range(len(entries))
                     if entries[idx][0] == gi and owner_of[idx] == self._rank]
            if owned:
                owned_any = True
            inner_groups.append({**hyper, 'params': owned})
        if not owned_any:
            # A rank may own no parameter when there are fewer parameters than
            # ranks; give the inner optimizer a dummy so its step() is valid.
            ref = entries[0][1]
            dtype = ref.dtype if ref.is_floating_point() else torch.float32
            self._dummy = torch.nn.Parameter(
                torch.zeros(1, dtype=dtype, device=ref.device), requires_grad=True
            )
            inner_groups[0] = dict(inner_groups[0], params=[self._dummy])
        self._entries = entries
        self._owner_of = owner_of
        self._inner = type(template)(inner_groups)

    # ------------------------------------------------------------------ helpers
    def _backend(self) -> str:
        return dist.get_backend(self.group) if self.group is not None else dist.get_backend()

    def _reduce_scatter(self, flat_grad: torch.Tensor, recv: torch.Tensor,
                        chunk: int) -> None:
        if self._backend() == 'gloo':
            dist.all_reduce(flat_grad, op=dist.ReduceOp.SUM, group=self.group)
            recv.copy_(flat_grad[self._rank * chunk:(self._rank + 1) * chunk])
        else:
            dist.reduce_scatter_tensor(
                recv, flat_grad.contiguous(), op=dist.ReduceOp.SUM, group=self.group
            )

    def _all_gather_shard(self, shard: torch.Tensor) -> torch.Tensor:
        world = self._world_size
        if self._backend() == 'gloo':
            chunks = [shard.new_empty(shard.numel()) for _ in range(world)]
            dist.all_gather(chunks, shard.contiguous(), group=self.group)
            return torch.cat(chunks)
        out = shard.new_empty(shard.numel() * world)
        dist.all_gather_into_tensor(out, shard.contiguous(), group=self.group)
        return out

    # ------------------------------------------------------------ grad reduction
    def _reduce_grads_element(self) -> None:
        for m in self._groups:
            shard = m['shard']
            if shard is None:
                continue
            dtype, device = m['dtype'], m['device']
            grads = []
            for p in m['params']:
                if p.grad is None:
                    grads.append(torch.zeros(p.numel(), dtype=dtype, device=device))
                else:
                    grads.append(p.grad.detach().reshape(-1).clone())
            flat_grad = torch.cat(grads)
            if flat_grad.numel() < m['padded_numel']:
                flat_grad = torch.cat([
                    flat_grad,
                    torch.zeros(
                        m['padded_numel'] - flat_grad.numel(),
                        dtype=dtype, device=device,
                    ),
                ])
            recv = torch.empty(m['chunk'], dtype=dtype, device=device)
            self._reduce_scatter(flat_grad, recv, m['chunk'])
            if self._average:
                recv.div_(self._world_size)
            shard.grad = recv
        self._clip_element()

    def _clip_element(self) -> None:
        if self._grad_clip_norm is None:
            return
        total = None
        for m in self._groups:
            shard = m['shard']
            if shard is not None and shard.grad is not None:
                s = shard.grad.detach().float().pow(2).sum()
                total = s if total is None else total + s
        if total is None:
            return
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.group)
        norm = total.sqrt().item()
        if norm > self._grad_clip_norm:
            coef = self._grad_clip_norm / (norm + 1e-6)
            for m in self._groups:
                shard = m['shard']
                if shard is not None and shard.grad is not None:
                    shard.grad.mul_(coef)

    def _reduce_grads_param(self) -> None:
        for _, p in self._entries:
            if p.grad is None:
                continue
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=self.group)
            if self._average:
                p.grad.div_(self._world_size)
        self._clip_param()

    def _clip_param(self) -> None:
        if self._grad_clip_norm is None:
            return
        total = None
        for _, p in self._entries:
            if p.grad is None:
                continue
            s = p.grad.detach().float().pow(2).sum()
            total = s if total is None else total + s
        if total is None:
            return
        norm = total.sqrt().item()
        if norm > self._grad_clip_norm:
            coef = self._grad_clip_norm / (norm + 1e-6)
            for _, p in self._entries:
                if p.grad is not None:
                    p.grad.mul_(coef)

    # ---------------------------------------------------------------- update
    def _sync_element_params(self) -> None:
        with torch.no_grad():
            for m in self._groups:
                shard = m['shard']
                if shard is None:
                    continue
                gathered = self._all_gather_shard(shard.detach())
                flat = gathered[:m['numel']]
                for (offset, n), p in zip(m['offsets'], m['params']):
                    p.data.copy_(flat[offset:offset + n].view_as(p))

    def _sync_param_params(self) -> None:
        for idx, (_, p) in enumerate(self._entries):
            owner = self._owner_of[idx]
            src = dist.get_global_rank(self.group, owner)
            dist.broadcast(p.data, src=src, group=self.group)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not self._distributed:
            self._inner.step()
            return loss
        if self._shard_mode == 'element':
            self._reduce_grads_element()
            self._inner.step()
            self._sync_element_params()
        else:
            self._reduce_grads_param()
            self._inner.step()
            self._sync_param_params()
        return loss

    def zero_grad(self, set_to_none: bool = True):
        self._inner.zero_grad(set_to_none=set_to_none)
        for g in self._template.param_groups:
            for p in g['params']:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def sync_from_params(self) -> None:
        '''Refresh element shards from the current full parameters.

        Call after loading model weights into an optimizer that was built from
        the pre-load parameters (``load_state_payload`` does this).
        '''
        if not self._distributed or self._shard_mode != 'element':
            return
        world = self._world_size
        with torch.no_grad():
            for m in self._groups:
                shard = m['shard']
                if shard is None:
                    continue
                flat = torch.cat([p.detach().reshape(-1) for p in m['params']])
                start = self._rank * m['chunk']
                piece = flat[start:start + m['chunk']].clone()
                if piece.numel() < m['chunk']:
                    piece = torch.cat([
                        piece,
                        torch.zeros(m['chunk'] - piece.numel(), dtype=piece.dtype, device=piece.device),
                    ])
                shard.copy_(piece)

    # ---------------------------------------------------------------- state
    def state_dict(self):
        return {
            '__zero_redundancy__': {
                'world_size': self._world_size,
                'shard_mode': self._shard_mode,
                'average': self._average,
            },
            'optimizer': self._inner.state_dict(),
        }

    def load_state_dict(self, state_dict):
        if isinstance(state_dict, dict) and '__zero_redundancy__' in state_dict:
            meta = state_dict['__zero_redundancy__']
            if int(meta.get('world_size', 1)) != self._world_size:
                raise ValueError(
                    'ZeRO checkpoint world_size mismatch: checkpoint has '
                    f"{meta.get('world_size')} but current world_size is {self._world_size}"
                )
            if meta.get('shard_mode') != self._shard_mode:
                raise ValueError(
                    'ZeRO checkpoint shard_mode mismatch: checkpoint has '
                    f"{meta.get('shard_mode')} but current shard_mode is {self._shard_mode}"
                )
            self._inner.load_state_dict(_clone_state(state_dict['optimizer']))
        else:
            self._inner.load_state_dict(_clone_state(state_dict))
        # The inner optimizer's load_state_dict replaces its param_groups and
        # clones state; refresh the delegated references so schedulers and
        # callers that inspect the wrapper stay in sync.
        self.param_groups = self._inner.param_groups
        self.defaults = self._inner.defaults
        self.state = self._inner.state
