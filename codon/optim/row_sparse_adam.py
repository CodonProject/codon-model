'''Row-sparse AdamW for huge embedding tables.

The Engram lookup table (5.7B parameters in the paper) receives gradients on a
tiny fraction of rows per step. Materializing a dense ``[num_tables,
table_size, head_dim]`` gradient and dense optimizer state costs tens of GB, so
:class:`RowSparseAdam` accepts the sparse COO gradient produced by
``Engram(config=EngramConfig(..., sparse_grad=True))`` and keeps per-row Adam
state lazily, only for rows that were actually touched.

State is stored as page-style tensors (``row_ids`` + ``exp_avg`` +
``exp_avg_sq``), not a Python dict, so the hot path is fully vectorized: a
``searchsorted`` locates the touched rows, the moments are gathered into one
contiguous ``[U, head_dim]`` block, Adam is applied with a handful of kernels,
and the moments and parameters are scattered back.  Newly touched rows are
appended to the sorted ``row_ids`` page (the page is re-sorted only when new
rows arrive, so steady-state steps do no sorting at all).

Semantics match AdamW on the touched rows: bias-corrected first/second moments,
same betas/eps, optional decoupled weight decay. Rows that were not touched are
left exactly unchanged (and have no state). This is *not* the same as
``torch.optim.SparseAdam`` for weight decay, but with the paper's ``wd=0``
Engram setting the two coincide.

``state_dtype`` optionally stores the two moment tensors at lower precision
(e.g. ``torch.float16`` / ``torch.bfloat16``) to halve the per-row state; the
update itself is computed in fp32.  The fp32 state is still exact for the
common configuration.
'''

from typing import Iterable, Optional, Tuple

import torch

from .base import BasicOptimizer

__all__ = ['RowSparseAdam']


class RowSparseAdam(BasicOptimizer):
    '''AdamW variant with lazily allocated per-row state for embedding tables.

    Args:
        params: Iterable of parameters, or parameter groups. Parameters may be
            any shape; sparse gradients are interpreted as element coordinates
            ``(table, row, head)`` with the last dimension indexing the row.
        lr: Learning rate.
        betas: Adam ``(beta1, beta2)``.
        eps: Adam epsilon.
        weight_decay: Decoupled (AdamW-style) weight decay; ignored for
            untouched rows. Engram uses 0.
        state_dtype: Optional dtype for the moment tensors. ``None`` keeps
            ``param.dtype`` (fp32 for the Engram table).  A lower-precision
            dtype halves the state memory; the update math still runs in fp32.
    '''

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        state_dtype: Optional[torch.dtype] = None,
    ):
        if lr < 0.0:
            raise ValueError(f'Invalid learning rate: {lr}')
        if eps < 0.0:
            raise ValueError(f'Invalid epsilon: {eps}')
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f'Invalid betas: {betas}')
        if weight_decay < 0.0:
            raise ValueError(f'Invalid weight_decay: {weight_decay}')
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            state_dtype=state_dtype,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr = group['lr']
            eps = group['eps']
            wd = group['weight_decay']
            state_dtype = group.get('state_dtype')
            for param in group['params']:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                state['step'] = state.get('step', 0) + 1
                if grad.is_sparse:
                    self._sparse_step(
                        param, grad, state, lr, beta1, beta2, eps, wd,
                        state_dtype,
                    )
                else:
                    self._dense_step(
                        param, grad, state, lr, beta1, beta2, eps, wd,
                    )
        return loss

    # ------------------------------------------------------------------
    # sparse (row) path
    # ------------------------------------------------------------------

    def _empty_state(self, param, state, state_dtype):
        dtype = state_dtype or param.dtype
        head_dim = param.shape[-1]
        state['row_ids'] = torch.empty(0, dtype=torch.long, device=param.device)
        state['exp_avg'] = torch.empty(
            (0, head_dim), dtype=dtype, device=param.device
        )
        state['exp_avg_sq'] = torch.empty(
            (0, head_dim), dtype=dtype, device=param.device
        )

    def _sparse_step(
        self, param, grad, state, lr, beta1, beta2, eps, wd, state_dtype,
    ):
        if param.dim() < 2:
            raise ValueError(
                'RowSparseAdam sparse gradients need a parameter with at least '
                f'2 dims; got {tuple(param.shape)}'
            )
        head_dim = param.shape[-1]
        if not param.is_contiguous():
            raise ValueError(
                'RowSparseAdam sparse tables must be contiguous; got strides '
                f'{param.stride()} for shape {tuple(param.shape)}'
            )
        grad = grad.coalesce()
        indices, values = grad.indices(), grad.values()
        rows_per_table = param.shape[1]
        if values.dim() == 1:
            # 3-D COO ``(table, row, head)``: scatter scalar values into the
            # per-row ``[head_dim]`` gradient vectors.
            row_id = indices[0] * rows_per_table + indices[1]
            # coalesce() already sorts by flat index, so the row numbers are non-decreasing: unique_consecutive
            # is semantically equivalent but scans once (unique needs a sort, which is hot when U is large).
            unique, inverse = torch.unique_consecutive(row_id, return_inverse=True)
            aggregated = values.new_zeros((unique.numel(), head_dim))
            aggregated.index_put_(
                (inverse, indices[2]), values, accumulate=True
            )
        else:
            values = values.reshape(-1, head_dim)
            # Linear row id across all tables; the last grad index selects the
            # head coordinate.
            table_idx, row_idx = indices[0], indices[1]
            row_id = table_idx * rows_per_table + row_idx
            unique, inverse = torch.unique_consecutive(row_id, return_inverse=True)
            aggregated = values.new_zeros((unique.numel(), head_dim))
            aggregated.index_add_(0, inverse, values)
        if unique.numel() == 0:
            return

        if 'row_ids' not in state:
            self._empty_state(param, state, state_dtype)
        row_ids = state['row_ids']
        exp_avg = state['exp_avg']
        exp_avg_sq = state['exp_avg_sq']

        # Locate the touched rows in the sorted page.
        if row_ids.numel() == 0:
            new_mask = torch.ones(
                unique.numel(), dtype=torch.bool, device=param.device
            )
            slot = torch.zeros(
                unique.numel(), dtype=torch.long, device=param.device
            )
        else:
            pos = torch.searchsorted(row_ids, unique)
            pos_clamped = pos.clamp(max=row_ids.numel() - 1)
            hit = (pos < row_ids.numel()) & (
                row_ids[pos_clamped] == unique
            )
            slot = torch.where(
                hit, pos, torch.zeros_like(pos)
            )
            new_mask = ~hit

        # Append newly touched rows.  Re-sorting keeps ``row_ids`` sorted so
        # subsequent steps can use a pure ``searchsorted`` (no sort at all once
        # every row of the working set has been seen at least once).
        if new_mask.any():
            new_ids = unique[new_mask]
            n_new = new_ids.numel()
            dtype = state_dtype or param.dtype
            if row_ids.numel() == 0:
                # First touch: ``unique`` is already sorted (it comes from a
                # coalesced COO gradient), so skip the concat/argsort/searchsorted
                # round-trip entirely.
                row_ids = new_ids
                exp_avg = torch.zeros(
                    (n_new, head_dim), dtype=dtype, device=param.device
                )
                exp_avg_sq = torch.zeros(
                    (n_new, head_dim), dtype=dtype, device=param.device
                )
                slot = torch.arange(n_new, device=param.device)
            else:
                pad = torch.zeros(
                    (n_new, head_dim), dtype=dtype, device=param.device
                )
                row_ids = torch.cat([row_ids, new_ids])
                exp_avg = torch.cat([exp_avg, pad], 0)
                exp_avg_sq = torch.cat([exp_avg_sq, pad], 0)
                order = torch.argsort(row_ids)
                row_ids = row_ids[order]
                exp_avg = exp_avg[order]
                exp_avg_sq = exp_avg_sq[order]
                slot = torch.searchsorted(row_ids, unique)
            state['row_ids'] = row_ids
            state['exp_avg'] = exp_avg
            state['exp_avg_sq'] = exp_avg_sq

        # Vectorized Adam on the touched rows; math in fp32, state stored at
        # ``state_dtype``.
        m = exp_avg.index_select(0, slot).float()
        v = exp_avg_sq.index_select(0, slot).float()
        agg = aggregated.float()
        m.mul_(beta1).add_(agg, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(agg, agg, value=1.0 - beta2)
        step = state['step']
        bias1 = 1.0 - beta1 ** step
        bias2 = 1.0 - beta2 ** step
        # Keep ``m``/``v`` as the raw moments; bias correction only applies to
        # the update (in-place division here would corrupt the stored state).
        update = m / bias1
        update = update / ((v / bias2).sqrt() + eps)

        store_dtype = exp_avg.dtype
        exp_avg.index_copy_(0, slot, m.to(store_dtype))
        exp_avg_sq.index_copy_(0, slot, v.to(store_dtype))

        flat = param.view(-1, head_dim)
        flat_rows = flat.index_select(0, unique)
        if wd:
            update = update.add(flat_rows.float(), alpha=wd)
        updated = flat_rows.float() - lr * update
        flat.index_copy_(0, unique, updated.to(param.dtype))

    # ------------------------------------------------------------------
    # dense path (kept for completeness; Engram's table is always sparse)
    # ------------------------------------------------------------------

    def _dense_step(self, param, grad, state, lr, beta1, beta2, eps, wd):
        if 'exp_avg' not in state:
            state['exp_avg'] = torch.zeros_like(param)
            state['exp_avg_sq'] = torch.zeros_like(param)
        exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
        if grad.is_sparse:
            grad = grad.to_dense()
        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        step = state['step']
        bias1 = 1.0 - beta1 ** step
        bias2 = 1.0 - beta2 ** step
        denom = (exp_avg_sq / bias2).sqrt_().add_(eps)
        if wd:
            param.mul_(1.0 - lr * wd)
        param.addcdiv_(exp_avg / bias1, denom, value=-lr)

    # ------------------------------------------------------------------
    # checkpoint compatibility
    # ------------------------------------------------------------------

    def load_state_dict(self, state_dict):
        '''Load a state dict, migrating the legacy ``rows`` dict and restoring
        the configured moment dtype when it is lower than the parameter dtype.
        '''
        super().load_state_dict(state_dict)
        for param, state in self.state.items():
            if 'rows' in state:
                rows = state.pop('rows')
                if rows:
                    ids = sorted(rows)
                    state['row_ids'] = torch.tensor(
                        ids, dtype=torch.long, device=param.device
                    )
                    state['exp_avg'] = torch.stack(
                        [rows[i][0] for i in ids]
                    ).to(param.device)
                    state['exp_avg_sq'] = torch.stack(
                        [rows[i][1] for i in ids]
                    ).to(param.device)
                else:
                    self._empty_state(
                        param,
                        state,
                        next(iter(self.param_groups))['state_dtype'],
                    )
            if 'exp_avg' in state and state['exp_avg'].dim() == 2:
                # Restore the intended state dtype (torch's loader casts to the
                # parameter dtype, which would silently promote fp16 moments).
                state_dtype = None
                for group in self.param_groups:
                    if param in group['params']:
                        state_dtype = group.get('state_dtype')
                        break
                if state_dtype is not None:
                    state['exp_avg'] = state['exp_avg'].to(state_dtype)
                    state['exp_avg_sq'] = state['exp_avg_sq'].to(state_dtype)
            for key in ('row_ids',):
                if key in state:
                    state[key] = state[key].to(param.device)
