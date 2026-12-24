from codon import *
from .base import BasicOptimizer


@torch.compile(fullgraph=True, dynamic=True)
def muon_kernel_step(
    p_data, grad, buf, lr, scale, momentum, nesterov, ns_steps,
    weight_decay=0.0,
):
    '''
    Core kernel step for Muon optimizer.

    Performs the Newton-Schulz iteration for orthogonalization and updates the parameter tensor.

    Args:
        p_data: Parameter tensor to be updated in-place.
        grad: Gradient tensor for the parameter.
        buf: Momentum buffer tensor.
        lr: 0-dim tensor holding the learning rate. Kept as a tensor so
            torch.compile does not specialize the graph on the scalar value.
        scale: 0-dim tensor holding max(rows, cols) ** 0.5. Cached per matrix
            shape by ``Muon`` so changing the learning rate never refills it.
        momentum: Momentum coefficient.
        nesterov: Whether to use Nesterov momentum.
        ns_steps: Number of Newton-Schulz iterations.
        weight_decay: Decoupled weight decay coefficient.
    '''
    original_shape = grad.shape

    if len(original_shape) > 2:
        grad = grad.view(original_shape[0], -1)

    # Decoupled weight decay (Loshchilov & Hutter), applied before the update
    # and folded into the compiled graph so it costs no extra launch.
    if weight_decay != 0.0:
        p_data.mul_(1.0 - lr * weight_decay)

    buf.mul_(momentum).add_(grad)
    g = grad.add(buf, alpha=momentum) if nesterov else buf

    M, N = g.shape
    transpose = M > N
    if transpose:
        g = g.T
        
    X = g.to(torch.float32)
    X = X / (X.norm() + 1e-7)
    # Newton-Schulz only needs a few digits of orthogonalization accuracy; on CUDA
    # tensor cores the bf16 matmuls are ~2x faster than fp32/TF32 ones.  The
    # normalization stays in fp32 so the iteration scale is unaffected.
    if g.is_cuda and g.dtype in (torch.float32, torch.bfloat16, torch.float16):
        X = X.to(torch.bfloat16)
    
    a, b, c = 3.4445, -4.7750, 2.0315
    
    for _ in range(ns_steps):
        XXT = X @ X.T
        XXT2 = XXT @ XXT
        X = torch.addmm(X, b * XXT + c * XXT2, X, beta=a, alpha=1.0)
        
    if transpose:
        X = X.T
        
    g_orth = X.to(grad.dtype)
    
    if len(original_shape) > 2:
        g_orth = g_orth.view(original_shape)

    # Apply the update. `lr` and `scale` are 0-dim tensors so the compiled graph
    # does not specialize on the scalar value (a plain python float would make
    # every learning-rate change and every distinct matrix size recompile it).
    p_data.add_(g_orth * (lr * scale), alpha=-1.0)


class Muon(BasicOptimizer):
    '''
    Muon Optimizer.

    A momentum-based optimizer that uses Newton-Schulz orthogonalization to improve
    convergence. Designed for large-scale training with 2D (linear) and 4D (convolutional)
    weight matrices.

    The optimizer maintains a momentum buffer and applies orthogonalization to the
    gradient before updating parameters, which helps maintain stable updates and
    improves conditioning.

    Args:
        params: Iterable of parameters to optimize.
        lr (float): Learning rate. Default: 1e-3.
        momentum (float): Momentum factor. Must be in [0, 1). Default: 0.95.
        nesterov (bool): Enables Nesterov momentum. Default: True.
        ns_steps (int): Number of Newton-Schulz iterations for orthogonalization.
                       Higher values give better approximation but cost more. Default: 5.
        weight_decay (float): Decoupled weight decay coefficient (applied as
                       ``p *= (1 - lr * weight_decay)`` before the orthogonalized
                       update). Default: 0.0.

    Raises:
        ValueError: If learning rate is negative or momentum is outside [0, 1).
        ValueError: If gradient tensor has fewer than 2 dimensions (Muon only supports 2D/4D weights).
    '''

    def __init__(self, params, lr=1e-3, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0, *args, **kwargs):
        if lr < 0.0:
            raise ValueError(f'Invalid learning rate: {lr}')
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f'Invalid momentum value: {momentum}')
        if weight_decay < 0.0:
            raise ValueError(f'Invalid weight decay: {weight_decay}')

        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        # Reusable 0-dim device tensors. The learning rate changes every step
        # (scheduler), so it gets one cached tensor per (dtype, device) that is
        # refilled at most once per step; the dimension scale is constant per
        # matrix shape and gets its own cache entry, which also stops shapes
        # with different dimensions from refilling each other every step.
        self._lr_cache = {}
        self._scale_cache = {}

    def _batched_step(self, group, entries):
        '''Orthogonalize same-shape matrices with batched Newton-Schulz matmuls.

        A 50M decoder has ~38 Muon matrices; calling the single-matrix kernel
        per parameter launches ~570 small GEMMs per step.  Grouping matrices by
        their (possibly transposed) shape turns each Newton-Schulz iteration
        into three ``bmm``/``baddbmm`` calls while keeping the per-parameter
        momentum buffers and checkpoint layout unchanged.  Only used on CUDA for
        dense parameters; CPU / sparse / single-matrix cases keep the original
        per-parameter path.
        '''
        lr = group['lr']
        momentum = group['momentum']
        nesterov = group['nesterov']
        ns_steps = group['ns_steps']
        weight_decay = group.get('weight_decay', 0.0)

        p_datas, grads, bufs, shapes = [], [], [], []
        for p, grad, buf in entries:
            shape = grad.shape
            flat = grad.view(shape[0], -1) if len(shape) > 2 else grad
            grads.append(flat)
            bufs.append(buf)
            p_datas.append(p.data)
            shapes.append(shape)

        if weight_decay != 0.0:
            torch._foreach_mul_(p_datas, 1.0 - lr * weight_decay)
        if momentum != 0.0:
            torch._foreach_mul_(bufs, momentum)
        torch._foreach_add_(bufs, grads)
        gs = (torch._foreach_add(grads, bufs, alpha=momentum)
              if nesterov else bufs)

        buckets = {}
        for index, g in enumerate(gs):
            rows, cols = g.shape
            transpose = rows > cols
            oriented = g.T if transpose else g
            key = (tuple(oriented.shape), g.dtype, g.device)
            buckets.setdefault(key, []).append((index, transpose))

        a, b, c = 3.4445, -4.7750, 2.0315
        for (oriented_shape, dtype, device), items in buckets.items():
            X = torch.stack(
                [gs[i].T if transpose else gs[i] for i, transpose in items]
            ).to(torch.float32)
            norms = X.flatten(1).norm(dim=1).clamp(min=1e-7)
            X = (X / norms.view(-1, 1, 1)).to(torch.bfloat16)
            for _ in range(ns_steps):
                XXT = torch.bmm(X, X.transpose(1, 2))
                XXT2 = torch.bmm(XXT, XXT)
                X = torch.baddbmm(X, b * XXT + c * XXT2, X,
                                  beta=a, alpha=1.0)
            # Cast the whole bucket once and apply all parameter updates with a
            # single foreach launch (same shape bucket -> same Muon scale).
            X = X.to(dtype)
            updates, bucket_params = [], []
            for offset, (index, transpose) in enumerate(items):
                g_orth = X[offset].T if transpose else X[offset]
                if g_orth.shape != shapes[index]:
                    g_orth = g_orth.reshape(shapes[index])
                updates.append(g_orth)
                bucket_params.append(p_datas[index])
            scale = max(oriented_shape[0], oriented_shape[1]) ** 0.5
            torch._foreach_add_(bucket_params, updates, alpha=-lr * scale)

    def _lr_tensor(self, lr, dtype, device):
        key = (dtype, device)
        cached = self._lr_cache.get(key)
        if cached is None:
            tensor = torch.tensor(lr, dtype=dtype, device=device)
            self._lr_cache[key] = (tensor, lr)
            return tensor
        tensor, prev = cached
        if prev != lr:
            tensor.fill_(lr)
            self._lr_cache[key] = (tensor, lr)
        return tensor

    def _scale_tensor(self, scale, dtype, device):
        key = (dtype, device, scale)
        tensor = self._scale_cache.get(key)
        if tensor is None:
            tensor = torch.tensor(scale, dtype=dtype, device=device)
            self._scale_cache[key] = tensor
        return tensor

    @torch.no_grad()
    def step(self, closure=None):
        '''
        Performs a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model and
                                          returns the loss. Used for LBFGS-style
                                          optimizers but included for compatibility.

        Returns:
            torch.Tensor or None: The loss value if closure is provided, otherwise None.
        '''
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            nesterov = group['nesterov']
            ns_steps = group['ns_steps']
            weight_decay = group.get('weight_decay', 0.0)

            entries = []
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if len(grad.shape) < 2:
                    raise ValueError('Muon only supports 2D/4D weights.')

                state = self.state[p]
                
                if 'momentum_buffer' not in state:
                    flat_shape = (grad.shape[0], -1) if len(grad.shape) > 2 else grad.shape
                    state['momentum_buffer'] = torch.zeros(flat_shape, dtype=grad.dtype, device=grad.device)

                buf = state['momentum_buffer']
                entries.append((p, grad, buf))

            if (len(entries) > 1 and entries[0][1].is_cuda
                    and all(not g.is_sparse for _, g, _ in entries)):
                self._batched_step(group, entries)
                continue

            for p, grad, buf in entries:
                scale = max(grad.shape[0], grad.shape[1] if len(grad.shape) > 1 else 1) ** 0.5
                lr_tensor = self._lr_tensor(lr, grad.dtype, grad.device)
                scale_tensor = self._scale_tensor(scale, grad.dtype, grad.device)

                muon_kernel_step(
                    p_data=p.data,
                    grad=grad,
                    buf=buf,
                    lr=lr_tensor,
                    scale=scale_tensor,
                    momentum=momentum,
                    nesterov=nesterov,
                    ns_steps=ns_steps,
                    weight_decay=weight_decay,
                )
                
        return loss
