from .tensor_utils import prepare_input_tensor
from .meta import is_exporting
from .filters import gaussian_blur_2d, compute_image_gradients, get_gaussian_kernel_2d
from .color import rgb_to_gray, rgb_to_lab
from .nms import nms_2d_suppression, nms_2d_peaks
from .math import angle_diff, solve_3x3, l2_hys_normalize

from .attention import AttentionOutput, apply_attention
from .value_residual import ValueResidualState
# int8 kernel 已迁到 `codon.qat.int8`；保留这里的旧路径（`HAS_TRITON_INT8` 别名不变）。
from codon.qat.int8 import (
    HAS_TRITON as HAS_TRITON_INT8,
    dequantize,
    int8_gemm,
    quantize_per_channel,
    quantize_per_token,
    w8a8_linear,
)
from .bio import (
    anti_hebbian_update,
    bcm_update,
    covariance_update,
    eligibility_trace_update,
    hebbian_update,
    instar_update,
    local_error_driven_update,
    oja_update,
    rate_based_stdp_update,
    reward_modulated_hebbian_update,
    synaptic_scaling_update,
    vogels_sprekeler_update,
)
from .pixelshuffle import pixel_shuffle, unpixel_shuffle
from .manifold import riemannian_manifold_linear, riemannian_manifold_conv2d
from .fourier import apply_fourier_mixing
from .complex import (
    complex_relu,
    complex_silu,
    complex_sigmoid,
    mod_relu,
    mod_silu,
    mod_sigmoid,
)
from .cv import (
    apply_canny,
    apply_elsd,
    apply_hog,
    apply_hough,
    apply_lsd,
    apply_shape_matching,
    apply_sift,
    apply_slic,
    apply_template_matching,
)
from .clustering import (
    apply_dbscan,
    apply_kmeans,
    apply_peak_clustering,
    compute_dbscan,
    compute_kmeans,
    compute_peak_clustering,
)

__all__ = [
    # tensor_utils
    'prepare_input_tensor',
    # meta
    'is_exporting',
    # filters
    'get_gaussian_kernel_2d',
    'gaussian_blur_2d',
    'compute_image_gradients',
    # color
    'rgb_to_gray',
    'rgb_to_lab',
    # nms
    'nms_2d_suppression',
    'nms_2d_peaks',
    # math_ops
    'angle_diff',
    'solve_3x3',
    'l2_hys_normalize',
    # attention
    'AttentionOutput',
    'apply_attention',
    # value_residual
    'ValueResidualState',
    # int8
    'HAS_TRITON_INT8',
    'quantize_per_token',
    'quantize_per_channel',
    'dequantize',
    'int8_gemm',
    'w8a8_linear',
    # bio
    'anti_hebbian_update',
    'bcm_update',
    'covariance_update',
    'eligibility_trace_update',
    'hebbian_update',
    'instar_update',
    'local_error_driven_update',
    'oja_update',
    'rate_based_stdp_update',
    'reward_modulated_hebbian_update',
    'synaptic_scaling_update',
    'vogels_sprekeler_update',
    # pixelshuffle
    'pixel_shuffle',
    'unpixel_shuffle',
    # manifold
    'riemannian_manifold_linear',
    'riemannian_manifold_conv2d',
    # fourier
    'apply_fourier_mixing',
    # complex
    'complex_relu',
    'complex_silu',
    'complex_sigmoid',
    'mod_relu',
    'mod_silu',
    'mod_sigmoid',
    # cv
    'apply_canny',
    'apply_elsd',
    'apply_hog',
    'apply_hough',
    'apply_lsd',
    'apply_shape_matching',
    'apply_sift',
    'apply_slic',
    'apply_template_matching',
    # clustering
    'apply_dbscan',
    'apply_kmeans',
    'apply_peak_clustering',
    'compute_dbscan',
    'compute_kmeans',
    'compute_peak_clustering',
]
