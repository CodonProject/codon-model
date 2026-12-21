'''Triton kernels for KDA's in-chunk C x C decay kernel.

The pure-torch implementation of ``chunk_kimi_delta_rule`` builds the two C x C
matrices

    attn[c, j] = sum_d q[c, d] k[j, d] exp(gamma[c, d] - gamma[j, d])   (c >= j)
    coll[c, j] = sum_d k[c, d] k[j, d] exp(gamma[c, d] - gamma[j, d])   (c > j)

with a binary-split loop of log2(C) batched matmuls plus a large number of
elementwise exp/mul/scatter kernels (the elementwise part dominates at small
chunk sizes).  The kernels here compute the same matrices with a tiled
factorisation so both outputs come out of a single launch (forward) and gradients
come out of a single launch (backward).

Tiling (BLOCK = 16):
  * off-diagonal tile (ti > tj): every row of the row block follows every column
    of the column block, so one reference point r = gamma[last row of the column
    block] works for the whole tile:
        A = (q*exp(gamma-r)) @ (k_col*exp(r-gamma_col))^T
        C = (k*exp(gamma-r)) @ (k_col*exp(r-gamma_col))^T
  * diagonal tile (ti == tj): same binary split as the torch code, but inside one
    program; for s = 1, 2, ..., BLOCK/2 rows in the lower half and columns in the
    upper half of every 2s block share the reference point gamma[base+s-1].
    exp arguments are clamped to <= 0, which is a no-op for valid entries (gamma
    is monotonically non-increasing) and keeps masked lanes finite.
  * the diagonal q_c . k_c is added directly in the diagonal tile.

Gradients are accumulated with ``tl.atomic_add`` (the same input row is touched
by multiple output tiles).  The forward/backward run in fp32 with IEEE ``tl.dot``
(no TF32) to match the accuracy of the torch operator.
'''
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised only without triton
    triton = None
    tl = None
    HAS_TRITON = False

_BLOCK = 16
_MAX_BLOCK_D = 256


@triton.jit
def _decay_fwd_kernel(
    q_ptr, k_ptr, g_ptr, attn_ptr, coll_ptr,
    C, Dk,
    BLOCK: tl.constexpr, BLOCK_D: tl.constexpr, N_S: tl.constexpr,
):
    bhn = tl.program_id(0)
    ti = tl.program_id(1)
    tj = tl.program_id(2)
    if ti < tj:
        return
    row0 = ti * BLOCK
    col0 = tj * BLOCK
    pos = tl.arange(0, BLOCK)
    ad = tl.arange(0, BLOCK_D)
    ar = row0 + pos
    ac = col0 + pos
    mask_r = ar < C
    mask_c = ac < C
    mask_d = ad < Dk
    qk_base = bhn * C * Dk
    cc_base = bhn * C * C
    row_base = qk_base + ar[:, None] * Dk + ad[None, :]
    col_base = qk_base + ac[:, None] * Dk + ad[None, :]

    q_row = tl.load(q_ptr + row_base, mask=mask_r[:, None] & mask_d[None, :], other=0.0)
    k_row = tl.load(k_ptr + row_base, mask=mask_r[:, None] & mask_d[None, :], other=0.0)
    g_row = tl.load(g_ptr + row_base, mask=mask_r[:, None] & mask_d[None, :], other=0.0)
    mask_rc = mask_r[:, None] & mask_c[None, :]

    if ti > tj:
        k_col = tl.load(k_ptr + col_base, mask=mask_c[:, None] & mask_d[None, :], other=0.0)
        g_col = tl.load(g_ptr + col_base, mask=mask_c[:, None] & mask_d[None, :], other=0.0)
        last_row = tl.minimum(col0 + BLOCK, C) - 1
        g_ref_off = tl.load(g_ptr + qk_base + last_row * Dk + ad, mask=mask_d, other=0.0)
        dr = tl.exp(tl.minimum(g_row - g_ref_off[None, :], 0.0))
        dc = tl.exp(tl.minimum(g_ref_off[None, :] - g_col, 0.0))
        a = tl.dot(q_row * dr, tl.trans(k_col * dc), input_precision='ieee')
        c = tl.dot(k_row * dr, tl.trans(k_col * dc), input_precision='ieee')
        tl.store(attn_ptr + cc_base + ar[:, None] * C + ac[None, :], a, mask=mask_rc)
        tl.store(coll_ptr + cc_base + ar[:, None] * C + ac[None, :], c, mask=mask_rc)
    else:
        acc_a = tl.zeros([BLOCK, BLOCK], dtype=tl.float32)
        acc_c = tl.zeros([BLOCK, BLOCK], dtype=tl.float32)
        for s_log in tl.static_range(0, N_S):
            s = 1 << s_log
            two_s = 2 * s
            ref_pos = (pos // two_s) * two_s + (s - 1)
            ref_global = tl.minimum(row0 + ref_pos, C - 1)
            g_ref_diag = tl.load(g_ptr + qk_base + ref_global[:, None] * Dk + ad[None, :],
                                 mask=mask_d[None, :], other=0.0)
            dr = tl.exp(tl.minimum(g_row - g_ref_diag, 0.0))
            dc = tl.exp(tl.minimum(g_ref_diag - g_row, 0.0))
            row_lower = (pos % two_s) >= s
            col_upper = (pos % two_s) < s
            qa = q_row * dr * row_lower[:, None]
            ka = k_row * dr * row_lower[:, None]
            kb = k_row * dc * col_upper[:, None]
            a = tl.dot(qa, tl.trans(kb), input_precision='ieee')
            c = tl.dot(ka, tl.trans(kb), input_precision='ieee')
            same_pair = (pos[:, None] // two_s) == (pos[None, :] // two_s)
            keep = same_pair & row_lower[:, None] & col_upper[None, :]
            acc_a += tl.where(keep, a, 0.0)
            acc_c += tl.where(keep, c, 0.0)
        diag = tl.sum(q_row * k_row, axis=1)
        acc_a += tl.where(pos[:, None] == pos[None, :], diag[:, None], 0.0)
        tl.store(attn_ptr + cc_base + ar[:, None] * C + ac[None, :], acc_a, mask=mask_rc)
        tl.store(coll_ptr + cc_base + ar[:, None] * C + ac[None, :], acc_c, mask=mask_rc)


@triton.jit
def _decay_bwd_kernel(
    q_ptr, k_ptr, g_ptr, da_ptr, dc_ptr,
    dq_ptr, dk_ptr, dg_ptr,
    C, Dk,
    BLOCK: tl.constexpr, BLOCK_D: tl.constexpr, N_S: tl.constexpr,
):
    bhn = tl.program_id(0)
    ti = tl.program_id(1)
    tj = tl.program_id(2)
    if ti < tj:
        return
    row0 = ti * BLOCK
    col0 = tj * BLOCK
    pos = tl.arange(0, BLOCK)
    ad = tl.arange(0, BLOCK_D)
    ar = row0 + pos
    ac = col0 + pos
    mask_r = ar < C
    mask_c = ac < C
    mask_d = ad < Dk
    qk_base = bhn * C * Dk
    cc_base = bhn * C * C
    row_base = qk_base + ar[:, None] * Dk + ad[None, :]
    col_base = qk_base + ac[:, None] * Dk + ad[None, :]
    mask_rc = mask_r[:, None] & mask_c[None, :]
    mask_rowd = mask_r[:, None] & mask_d[None, :]
    mask_cold = mask_c[:, None] & mask_d[None, :]

    q_row = tl.load(q_ptr + row_base, mask=mask_rowd, other=0.0)
    k_row = tl.load(k_ptr + row_base, mask=mask_rowd, other=0.0)
    g_row = tl.load(g_ptr + row_base, mask=mask_rowd, other=0.0)
    dA_tile = tl.load(da_ptr + cc_base + ar[:, None] * C + ac[None, :], mask=mask_rc, other=0.0)
    dC_tile = tl.load(dc_ptr + cc_base + ar[:, None] * C + ac[None, :], mask=mask_rc, other=0.0)

    if ti > tj:
        k_col = tl.load(k_ptr + col_base, mask=mask_cold, other=0.0)
        g_col = tl.load(g_ptr + col_base, mask=mask_cold, other=0.0)
        last_row = tl.minimum(col0 + BLOCK, C) - 1
        g_ref_off = tl.load(g_ptr + qk_base + last_row * Dk + ad, mask=mask_d, other=0.0)
        dr = tl.exp(tl.minimum(g_row - g_ref_off[None, :], 0.0))
        dc = tl.exp(tl.minimum(g_ref_off[None, :] - g_col, 0.0))
        qa = q_row * dr
        ka = k_row * dr
        kb = k_col * dc
        dqa = tl.dot(dA_tile, kb, input_precision='ieee')
        dka = tl.dot(dC_tile, kb, input_precision='ieee')
        dkb = tl.dot(tl.trans(dA_tile), qa, input_precision='ieee') + tl.dot(
            tl.trans(dC_tile), ka, input_precision='ieee')
        row_g = dqa * qa + dka * ka
        col_g = dkb * kb
        ref_g = tl.sum(col_g, axis=0) - tl.sum(row_g, axis=0)
        tl.atomic_add(dq_ptr + row_base, dqa * dr, mask=mask_rowd)
        tl.atomic_add(dk_ptr + row_base, dka * dr, mask=mask_rowd)
        tl.atomic_add(dk_ptr + col_base, dkb * dc, mask=mask_cold)
        tl.atomic_add(dg_ptr + row_base, row_g, mask=mask_rowd)
        tl.atomic_add(dg_ptr + col_base, -col_g, mask=mask_cold)
        tl.atomic_add(dg_ptr + qk_base + last_row * Dk + ad, ref_g, mask=mask_d)
    else:
        dq_acc = tl.zeros([BLOCK, BLOCK_D], dtype=tl.float32)
        dk_acc = tl.zeros([BLOCK, BLOCK_D], dtype=tl.float32)
        dg_acc = tl.zeros([BLOCK, BLOCK_D], dtype=tl.float32)
        for s_log in tl.static_range(0, N_S):
            s = 1 << s_log
            two_s = 2 * s
            ref_pos = (pos // two_s) * two_s + (s - 1)
            ref_raw = row0 + ref_pos
            ref_global = tl.minimum(ref_raw, C - 1)
            ref_valid = ref_raw < C
            g_ref_diag = tl.load(g_ptr + qk_base + ref_global[:, None] * Dk + ad[None, :],
                                 mask=mask_d[None, :], other=0.0)
            dr = tl.exp(tl.minimum(g_row - g_ref_diag, 0.0))
            dc = tl.exp(tl.minimum(g_ref_diag - g_row, 0.0))
            row_lower = (pos % two_s) >= s
            col_upper = (pos % two_s) < s
            qa = q_row * dr * row_lower[:, None]
            ka = k_row * dr * row_lower[:, None]
            kb = k_row * dc * col_upper[:, None]
            same_pair = (pos[:, None] // two_s) == (pos[None, :] // two_s)
            keep = same_pair & row_lower[:, None] & col_upper[None, :]
            dAs = tl.where(keep, dA_tile, 0.0)
            dCs = tl.where(keep, dC_tile, 0.0)
            dqa = tl.dot(dAs, kb, input_precision='ieee')
            dka = tl.dot(dCs, kb, input_precision='ieee')
            dkb = tl.dot(tl.trans(dAs), qa, input_precision='ieee') + tl.dot(
                tl.trans(dCs), ka, input_precision='ieee')
            dq_acc += dqa * dr
            dk_acc += dka * dr + dkb * dc
            row_g = dqa * qa + dka * ka
            col_g = dkb * kb
            dg_acc += row_g - col_g
            ref_contrib = col_g - row_g
            tl.atomic_add(
                dg_ptr + qk_base + ref_global[:, None] * Dk + ad[None, :],
                ref_contrib,
                mask=ref_valid[:, None] & mask_d[None, :],
            )
        diag_dA = tl.sum(tl.where(pos[:, None] == pos[None, :], dA_tile, 0.0), axis=1)
        dq_acc += diag_dA[:, None] * k_row
        dk_acc += diag_dA[:, None] * q_row
        tl.atomic_add(dq_ptr + row_base, dq_acc, mask=mask_rowd)
        tl.atomic_add(dk_ptr + row_base, dk_acc, mask=mask_rowd)
        tl.atomic_add(dg_ptr + row_base, dg_acc, mask=mask_rowd)


def _launch_params(C, Dk):
    block_d = max(16, triton.next_power_of_2(Dk))
    if block_d > _MAX_BLOCK_D:
        return None
    nt = (C + _BLOCK - 1) // _BLOCK
    n_s = _BLOCK.bit_length() - 1
    return nt, block_d, n_s


def decay_forward_triton(q, k, g):
    '''q, k, g: (BH, C, Dk) fp32 CUDA tensors (g already cumulative). Returns attn, coll (BH, C, C) fp32.'''
    BH, C, Dk = q.shape
    attn = torch.zeros(BH, C, C, device=q.device, dtype=torch.float32)
    coll = torch.zeros_like(attn)
    params = _launch_params(C, Dk)
    if params is None:
        raise ValueError(f'Dk={Dk} too large for the Triton KDA decay kernel (max {_MAX_BLOCK_D})')
    nt, block_d, n_s = params
    _decay_fwd_kernel[(BH, nt, nt)](
        q, k, g, attn, coll, C, Dk,
        BLOCK=_BLOCK, BLOCK_D=block_d, N_S=n_s,
    )
    return attn, coll


def decay_backward_triton(q, k, g, d_attn, d_coll):
    '''q, k, g: (BH, C, Dk); d_attn, d_coll: (BH, C, C). Returns dq, dk, dg.'''
    BH, C, Dk = q.shape
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dg = torch.zeros_like(g)
    params = _launch_params(C, Dk)
    if params is None:
        raise ValueError(f'Dk={Dk} too large for the Triton KDA decay kernel (max {_MAX_BLOCK_D})')
    nt, block_d, n_s = params
    _decay_bwd_kernel[(BH, nt, nt)](
        q, k, g, d_attn.contiguous(), d_coll.contiguous(),
        dq, dk, dg, C, Dk,
        BLOCK=_BLOCK, BLOCK_D=block_d, N_S=n_s,
    )
    return dq, dk, dg


class _TritonDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, g):
        q = q.contiguous()
        k = k.contiguous()
        g = g.contiguous()
        attn, coll = decay_forward_triton(q, k, g)
        ctx.save_for_backward(q, k, g)
        return attn, coll

    @staticmethod
    def backward(ctx, d_attn, d_coll):
        q, k, g = ctx.saved_tensors
        dq, dk, dg = decay_backward_triton(q, k, g, d_attn, d_coll)
        return dq, dk, dg


def in_chunk_decay_triton(q, k, g):
    '''Differentiable in-chunk decay kernel for (B, H, N, C, Dk) fp32 CUDA inputs.'''
    B, H, N, C, Dk = q.shape
    qf = q.reshape(-1, C, Dk)
    kf = k.reshape(-1, C, Dk)
    gf = g.reshape(-1, C, Dk)
    attn, coll = _TritonDecay.apply(qf, kf, gf)
    return attn.reshape(B, H, N, C, C), coll.reshape(B, H, N, C, C)
