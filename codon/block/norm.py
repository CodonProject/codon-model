from typing import Union
from codon.base import BasicModel
import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.ops import is_exporting


def _reshape_parameter(param: torch.Tensor, ndim: int, channel_first: bool) -> torch.Tensor:
    if channel_first and ndim > 2:
        shape = [1, param.numel()] + [1] * (ndim - 2)
        return param.view(shape)
    return param

HAS_NATIVE_RMSNORM = hasattr(nn, 'RMSNorm')


def _cast_weight_cached(module, name: str, weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    '''Cast a norm parameter to the input dtype, caching the cast for inference.
    Training paths always cast fresh so autograd keeps the link to the fp32
    parameter. The cache is keyed by the parameter identity/version/device.
    '''
    if weight.dtype == dtype:
        return weight
    is_tracing = False
    try:
        is_tracing = is_exporting() or torch.compiler.is_compiling()
    except Exception:
        pass
    if torch.is_grad_enabled() or is_tracing or weight.is_inference():
        return weight.to(dtype)
    cache = module.__dict__.get('_norm_cast_cache')
    if cache is None:
        cache = {}
        module.__dict__['_norm_cast_cache'] = cache
    key = (id(weight), weight._version, dtype, weight.device)
    entry = cache.get(name)
    if entry is not None and entry[0] == key:
        return entry[1]
    with torch.inference_mode(False), torch.no_grad():
        cast = weight.to(dtype)
    cache[name] = (key, cast)
    return cast


class _RMSNormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, eps, dim, zero_centered: bool):
        orig_dtype = x.dtype
        x_f32 = x.float()
        
        # compute the root mean square (RMS)
        ms = x_f32.pow(2).mean(dim=dim, keepdim=True)
        rsqrt_ms = torch.rsqrt(ms + eps)
        x_normed = x_f32 * rsqrt_ms
        
        ctx.save_for_backward(x_normed, gamma, rsqrt_ms)
        ctx.dim = dim
        ctx.orig_dtype = orig_dtype
        ctx.zero_centered = zero_centered
        
        # adjust the gamma shape
        gamma_reshaped = _reshape_parameter(gamma, x.ndim, dim == 1 or dim == -(x.ndim - 1))
        
        # ZCRMS uses (1 + gamma); plain RMS uses gamma directly
        scale = (1.0 + gamma_reshaped) if zero_centered else gamma_reshaped
        return (x_normed * scale).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x_normed, gamma, rsqrt_ms = ctx.saved_tensors
        dim = ctx.dim
        orig_dtype = ctx.orig_dtype
        zero_centered = ctx.zero_centered
        
        grad_output = grad_output.float()
        x_normed = x_normed.float()
        gamma = gamma.float()
        rsqrt_ms = rsqrt_ms.float()
        
        ndim = grad_output.ndim
        norm_dim = dim if dim >= 0 else ndim + dim
        channel_first = (norm_dim == 1 and ndim > 2)
        
        # 1. gradient with respect to gamma
        reduce_dims = list(range(ndim))
        reduce_dims.remove(norm_dim)
        d_gamma = (grad_output * x_normed).sum(dim=reduce_dims)
        
        # 2. gradient with respect to the input x
        gamma_reshaped = _reshape_parameter(gamma, ndim, channel_first)
        scale = (1.0 + gamma_reshaped) if zero_centered else gamma_reshaped
        d_x_normed = grad_output * scale
        
        mean_dot = (d_x_normed * x_normed).mean(dim=dim, keepdim=True)
        dx = rsqrt_ms * (d_x_normed - x_normed * mean_dot)
        
        return dx.to(orig_dtype), d_gamma.to(gamma.dtype), None, None, None


class _L1RMSNormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, eps, dim):
        orig_dtype = x.dtype
        x_f32 = x.float()
        
        # use the L1 norm (mean of absolute values) instead of the L2 norm
        mean_abs = x_f32.abs().mean(dim=dim, keepdim=True)
        scale = 1.0 / (mean_abs + eps)
        x_normed = x_f32 * scale
        
        ctx.save_for_backward(x_normed, gamma, scale, x)
        ctx.dim = dim
        ctx.orig_dtype = orig_dtype
        
        gamma_reshaped = _reshape_parameter(gamma, x.ndim, dim == 1 or dim == -(x.ndim - 1))
        return (x_normed * gamma_reshaped).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x_normed, gamma, scale, x = ctx.saved_tensors
        dim = ctx.dim
        orig_dtype = ctx.orig_dtype
        
        grad_output = grad_output.float()
        x_normed = x_normed.float()
        gamma = gamma.float()
        scale = scale.float()
        x = x.float()
        
        ndim = grad_output.ndim
        norm_dim = dim if dim >= 0 else ndim + dim
        channel_first = (norm_dim == 1 and ndim > 2)
        
        reduce_dims = list(range(ndim))
        reduce_dims.remove(norm_dim)
        
        d_gamma = (grad_output * x_normed).sum(dim=reduce_dims)
        
        gamma_reshaped = _reshape_parameter(gamma, ndim, channel_first)
        d_x_normed = grad_output * gamma_reshaped
        
        # derivative term of the L1 gradient (including the sign activation)
        d_mean_abs = (d_x_normed * x_normed).mean(dim=dim, keepdim=True)
        dx = scale * (d_x_normed - torch.sign(x) * d_mean_abs)
        
        return dx.to(orig_dtype), d_gamma.to(gamma.dtype), None, None


def _standardize(x, dim, eps):
    if not x.is_cuda or is_exporting():
        mean = x.mean(dim=dim, keepdim=True)
        var = x.var(dim=dim, keepdim=True, unbiased=False)
    else:
        var, mean = torch.var_mean(x, dim=dim, keepdim=True, unbiased=False)
    return (x - mean) * torch.rsqrt(var + eps)


class RMSNorm(BasicModel):
    """
    Root Mean Square Normalization (RMSNorm).
    Formula: y = (x / RMS(x)) * gamma
    """
    def __init__(self, d_model: int, eps: float = 1e-6, channel_first: bool = False, *, backend="auto"):
        super().__init__()
        if backend not in ("auto", "torch", "triton"):
            raise ValueError(f"Unknown RMSNorm backend {backend!r}")
        self.backend = backend
        self.eps = eps
        self.channel_first = channel_first
        self.gamma = nn.Parameter(torch.ones(d_model))

    def explain_backend(self, x):
        if self.backend != "triton":
            return "torch: native RMSNorm" if HAS_NATIVE_RMSNORM and not self.channel_first else "torch: reference RMSNorm"
        from codon.ops.residual_norm import fused_add_rmsnorm_eligible
        if self.channel_first or x.device != self.gamma.device or not fused_add_rmsnorm_eligible(x, x, self.gamma):
            return "unavailable: Triton requires compatible contiguous channel-last CUDA inputs"
        return "triton: standalone RMSNorm"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "triton":
            from codon.ops.residual_norm import fused_add_rmsnorm_eligible, triton_rmsnorm
            if (self.channel_first or x.device != self.gamma.device
                    or not fused_add_rmsnorm_eligible(x, x, self.gamma)):
                raise RuntimeError("Triton RMSNorm requires contiguous channel-last CUDA inputs and matching weights")
            return triton_rmsnorm(x, self.gamma, self.eps)
        dim = 1 if self.channel_first else -1
        
        if is_exporting() or ((self.channel_first or not HAS_NATIVE_RMSNORM)
                              and (x.dtype == torch.float64 or x.ndim == 1)):
            orig_dtype = x.dtype
            x_f32 = x if x.dtype == torch.float64 else x.float()
            rms = torch.rsqrt(x_f32.pow(2).mean(dim=dim, keepdim=True) + self.eps)
            x_normed = (x_f32 * rms).to(orig_dtype)
            gamma = _reshape_parameter(self.gamma, x.ndim, self.channel_first)
            return x_normed * gamma.to(orig_dtype)
        
        if HAS_NATIVE_RMSNORM and not self.channel_first:
            # the fused kernels (rms_norm) require input and weight to share a dtype; when the model is fp32 and the input bf16
            # (autocast), cast gamma to x.dtype to avoid "Mismatch dtype ... Cannot
            # dispatch to fused implementation" and a silent fallback to the slow path. Gradients still flow back to
            # the original fp32 parameter (the cast's backward is identity plus a dtype conversion).
            weight = _cast_weight_cached(self, 'gamma', self.gamma, x.dtype)
            return F.rms_norm(x, self.gamma.shape, weight=weight, eps=self.eps)
        else:
            return _RMSNormFunc.apply(x, self.gamma, self.eps, dim, False)


if HAS_NATIVE_RMSNORM:
    class NativeRMSNorm(nn.RMSNorm):
        '''`nn.RMSNorm` + dtype alignment.

        Under autocast, per-head QK-norm gets bf16/fp16 inputs with fp32 weights; PyTorch's fused
        `rms_norm` requires both to share a dtype, otherwise it prints "Mismatch dtype ... Cannot dispatch to
        fused implementation" and silently falls back to a slow implementation. Here the weight is cast to the input
        dtype before the call (the parameter itself stays fp32 and gradients pass back through the cast), keeping the `weight`
        parameter name for checkpoint compatibility.
        '''
        def forward(self, x):
            weight = self.weight
            if weight is not None:
                weight = _cast_weight_cached(self, 'weight', weight, x.dtype)
            return F.rms_norm(x, self.normalized_shape, weight, self.eps)
else:
    NativeRMSNorm = RMSNorm


class ZCRMSNorm(BasicModel):
    """
    Zero-Centered Root Mean Square Normalization (ZCRMSNorm).
    Formula: y = (x / RMS(x)) * (1 + gamma)
    """
    def __init__(self, d_model: int, eps: float = 1e-6, channel_first: bool = False):
        super().__init__()
        self.eps = eps
        self.channel_first = channel_first
        self.gamma = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = 1 if self.channel_first else -1
        
        if is_exporting() or x.dtype == torch.float64 or x.ndim == 1:
            orig_dtype = x.dtype
            x_f32 = x if x.dtype == torch.float64 else x.float()
            rms = torch.rsqrt(x_f32.pow(2).mean(dim=dim, keepdim=True) + self.eps)
            x_normed = (x_f32 * rms).to(orig_dtype)
            gamma = _reshape_parameter(self.gamma, x.ndim, self.channel_first)
            return x_normed * (1.0 + gamma.to(orig_dtype))
            
        return _RMSNormFunc.apply(x, self.gamma, self.eps, dim, True)


class LayerNorm(BasicModel):
    """Standard LayerNorm (supports Channel-First and automatic fallback for ONNX export)"""
    def __init__(self, d_model: int, eps: float = 1e-5, channel_first: bool = False):
        super().__init__()
        self.eps = eps
        self.channel_first = channel_first
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = 1 if self.channel_first else -1
        
        if not self.channel_first and not is_exporting():
            # As with RMSNorm: the fused layer_norm requires weight and input to share a dtype.
            weight = _cast_weight_cached(self, 'weight', self.weight, x.dtype)
            bias = _cast_weight_cached(self, 'bias', self.bias, x.dtype)
            return F.layer_norm(x, (x.size(-1),), weight, bias, self.eps)
            
        orig_dtype = x.dtype
        x_f32 = x if x.dtype == torch.float64 else x.float()
        x_normed = _standardize(x_f32, dim, self.eps)
        
        weight = _reshape_parameter(self.weight, x.ndim, self.channel_first)
        bias = _reshape_parameter(self.bias, x.ndim, self.channel_first)
        
        return (x_normed.to(orig_dtype) * weight.to(orig_dtype) + bias.to(orig_dtype))


class ZCLayerNorm(BasicModel):
    """Zero-centred LayerNorm (weights initialised to 0, more stable residual connections)"""
    def __init__(self, d_model: int, eps: float = 1e-5, channel_first: bool = False):
        super().__init__()
        self.eps = eps
        self.channel_first = channel_first
        self.weight = nn.Parameter(torch.zeros(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = 1 if self.channel_first else -1
        orig_dtype = x.dtype
        x_f32 = x if x.dtype == torch.float64 else x.float()
        x_normed = _standardize(x_f32, dim, self.eps)
        
        weight = _reshape_parameter(
            _cast_weight_cached(self, 'weight', self.weight, orig_dtype),
            x.ndim, self.channel_first)
        bias = _reshape_parameter(
            _cast_weight_cached(self, 'bias', self.bias, orig_dtype),
            x.ndim, self.channel_first)
        
        return (x_normed.to(orig_dtype) * (1.0 + weight) + bias)


class ScaleNorm(BasicModel):
    """Minimal scaling normalisation (L2 normalisation with a single scalar parameter)"""
    def __init__(self, d_model: int, eps: float = 1e-5, channel_first: bool = False):
        super().__init__()
        self.eps = eps
        self.channel_first = channel_first
        self.g = nn.Parameter(torch.tensor(d_model ** 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = 1 if self.channel_first else -1
        orig_dtype = x.dtype
        x_f32 = x if x.dtype == torch.float64 else x.float()
        
        l2_norm = torch.rsqrt(x_f32.pow(2).sum(dim=dim, keepdim=True) + self.eps)
        x_normed = (x_f32 * l2_norm).to(orig_dtype)
        
        g = _reshape_parameter(
            _cast_weight_cached(self, 'g', self.g, orig_dtype),
            x.ndim, self.channel_first)
        return x_normed * g


class L1RMSNorm(BasicModel):
    """
    L1-Norm Based RMSNorm (ultra-fast version for NPU/FPGA edge deployment).
    No roots and no powers, inference-friendly.
    """
    def __init__(self, d_model: int, eps: float = 1e-6, channel_first: bool = False):
        super().__init__()
        self.eps = eps
        self.channel_first = channel_first
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = 1 if self.channel_first else -1
        
        if is_exporting() or x.dtype == torch.float64 or x.ndim == 1:
            orig_dtype = x.dtype
            x_f32 = x if x.dtype == torch.float64 else x.float()
            mean_abs = x_f32.abs().mean(dim=dim, keepdim=True)
            x_normed = (x_f32 / (mean_abs + self.eps)).to(orig_dtype)
            gamma = _reshape_parameter(self.gamma, x.ndim, self.channel_first)
            return x_normed * gamma.to(orig_dtype)
            
        return _L1RMSNormFunc.apply(x, self.gamma, self.eps, dim)


class FRN(BasicModel):
    """
    Filter Response Normalization (FRN).
    Best suited to CV models with small batch sizes; normalises independently over the spatial dims inside each channel.
    """
    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        self.tau = nn.Parameter(torch.zeros(1, num_features, 1, 1))  # threshold activation parameter (TLU)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ndim = x.ndim
        if ndim < 3:
            raise ValueError(f"FRN requires input ndim >= 3, but got {ndim}")
            
        orig_dtype = x.dtype
        x_f32 = x.float()
        
        spatial_dims = list(range(2, ndim))
        nu2 = x_f32.pow(2).mean(dim=spatial_dims, keepdim=True)
        x_normed = x_f32 * torch.rsqrt(nu2 + self.eps)
        
        gamma = self.gamma
        beta = self.beta
        tau = self.tau
        if ndim != 4:
            shape = [1, x.size(1)] + [1] * (ndim - 2)
            gamma = gamma.view(shape)
            beta = beta.view(shape)
            tau = tau.view(shape)
            
        y = x_normed * gamma + beta
        return torch.max(y, tau).to(orig_dtype)


class EvoNormS0(BasicModel):
    """
    Evolving Normalization (EvoNorm-S0).
    Fuses the activation and the normalisation; supports Channel First layout [B, C, H, W] only.
    """
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        self.v = nn.Parameter(torch.ones(1, num_features, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"EvoNormS0 only supports 4D input [B, C, H, W], but got {x.ndim}D")
            
        orig_dtype = x.dtype
        x_f32 = x.float()
        
        var = x_f32.pow(2).mean(dim=(2, 3), keepdim=True)
        denominator = torch.sqrt(var + self.eps)
        
        # the numerator introduces a sigmoid gating mechanism based on the learnable parameter v
        numerator = x_f32 * torch.sigmoid(x_f32 * self.v)
        
        x_normed = (numerator / denominator).to(orig_dtype)
        return x_normed * self.gamma + self.beta



class FlexibleGroupNorm(BasicModel):
    """
    Flexible Group Normalization (adaptive GroupNorm).
    Handles axis conversion and reshaping automatically, supporting both Channel-First and Channel-Last.
    """
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, channel_first: bool = False):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.channel_first = channel_first
        
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        ndim = x.ndim
        
        if not self.channel_first:
            shape = x.shape
            b, c = shape[0], shape[-1]
            x_flat = x.view(b, -1, c)
            x_trans = x_flat.transpose(1, 2)  # [B, C, L]
        else:
            x_trans = x
            
        b_trans, c_trans = x_trans.size(0), x_trans.size(1)
        x_norm_input = x_trans.view(b_trans, c_trans, -1)  # flatten the spatial dims to support 1D/2D/3D
        
        y_flat = F.group_norm(
            x_norm_input, 
            num_groups=self.num_groups, 
            weight=self.weight, 
            bias=self.bias, 
            eps=self.eps
        )
        
        if not self.channel_first:
            y_trans = y_flat.transpose(1, 2)
            return y_trans.view(shape).to(orig_dtype)
        else:
            return y_flat.view_as(x).to(orig_dtype)


class FusedInstanceNorm2d(BasicModel):
    """
    InstanceNorm2d with ONNX fusion acceleration.
    Uses the equivalent GroupNorm operator to avoid being split into many small operators during ONNX export.
    """
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.group_norm(
            x, 
            num_groups=self.num_features, 
            weight=self.weight, 
            bias=self.bias, 
            eps=self.eps
        )



class ExportableSpectralNorm(BasicModel):
    """
    Hook-free spectral normalisation (Spectral Normalization) that is JIT / ONNX export friendly.
    """
    def __init__(self, module: Union[nn.Module, BasicModel], name: str = 'weight', n_power_iterations: int = 1, eps: float = 1e-12):
        super().__init__()
        self.module = module
        self.name = name
        self.n_power_iterations = n_power_iterations
        self.eps = eps

        if not hasattr(self.module, self.name):
            raise AttributeError(f"Module {self.module} has no parameter named {self.name}")

        weight = getattr(self.module, self.name)
        
        self.register_buffer('u', torch.randn(weight.size(0), 1))
        self.u.data = F.normalize(self.u.data, dim=0, eps=self.eps)
        
        delattr(self.module, self.name)
        self.register_parameter(self.name + "_orig", nn.Parameter(weight.data))

    @torch.no_grad()
    def _power_iteration(self, weight_mat: torch.Tensor) -> torch.Tensor:
        u = self.u
        v = None
        for _ in range(self.n_power_iterations):
            v = F.normalize(torch.matmul(weight_mat.t(), u), dim=0, eps=self.eps)
            u = F.normalize(torch.matmul(weight_mat, v), dim=0, eps=self.eps)
        
        if self.training:
            self.u.copy_(u)
        return u, v

    def forward(self, *args, **kwargs) -> torch.Tensor:
        weight_orig = getattr(self, self.name + "_orig")
        weight_mat = weight_orig.view(weight_orig.size(0), -1)
        
        if self.training or is_exporting():
            u, v = self._power_iteration(weight_mat)
        else:
            u = self.u
            v = F.normalize(torch.matmul(weight_mat.t(), u), dim=0, eps=self.eps)
            
        sigma = torch.matmul(u.t(), torch.matmul(weight_mat, v))
        weight_sn = weight_orig / (sigma + self.eps)
        
        setattr(self.module, self.name, weight_sn)
        return self.module(*args, **kwargs)


class WSConv2d(nn.Conv2d):
    """
    Weight Standardization Convolution.
    Normalises the filters before the convolution; usually combined with GroupNorm.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, eps=1e-5):
        super().__init__(in_channels, out_channels, kernel_size, 
                         stride, padding, dilation, groups, bias)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        w_mean = w.mean(dim=[1, 2, 3], keepdim=True)
        w_var = w.var(dim=[1, 2, 3], keepdim=True, unbiased=False)
        w_standardized = (w - w_mean) * torch.rsqrt(w_var + self.eps)
        
        return F.conv2d(
            x, w_standardized, self.bias, self.stride, 
            self.padding, self.dilation, self.groups
        )
