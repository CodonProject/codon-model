"""Public ops API, loaded by component family."""

from typing import TYPE_CHECKING
from codon._lazy import lazy_exports as _lazy_exports

if TYPE_CHECKING:
    from .tensor_utils import prepare_input_tensor as prepare_input_tensor
    from .meta import is_exporting as is_exporting
    from .filters import (
        gaussian_blur_2d as gaussian_blur_2d,
        compute_image_gradients as compute_image_gradients,
        get_gaussian_kernel_2d as get_gaussian_kernel_2d,
    )
    from .color import rgb_to_gray as rgb_to_gray, rgb_to_lab as rgb_to_lab
    from .nms import nms_2d_suppression as nms_2d_suppression, nms_2d_peaks as nms_2d_peaks
    from .math import (
        angle_diff as angle_diff,
        solve_3x3 as solve_3x3,
        l2_hys_normalize as l2_hys_normalize,
    )

    from .attention import (
        AttentionOutput as AttentionOutput,
        apply_attention as apply_attention,
        validate_chunk_attention_params as validate_chunk_attention_params,
    )
    from .value_residual import ValueResidualState as ValueResidualState
    from .scan import (
        linear_recurrence_scan as linear_recurrence_scan,
        linear_recurrence_scan_reference as linear_recurrence_scan_reference,
        parallel_scan as parallel_scan,
        parallel_scan_reference as parallel_scan_reference,
    )
    from .bio import (
        anti_hebbian_update as anti_hebbian_update,
        bcm_update as bcm_update,
        covariance_update as covariance_update,
        eligibility_trace_update as eligibility_trace_update,
        hebbian_update as hebbian_update,
        instar_update as instar_update,
        local_error_driven_update as local_error_driven_update,
        oja_update as oja_update,
        rate_based_stdp_update as rate_based_stdp_update,
        reward_modulated_hebbian_update as reward_modulated_hebbian_update,
        synaptic_scaling_update as synaptic_scaling_update,
        vogels_sprekeler_update as vogels_sprekeler_update,
    )
    from .pixelshuffle import pixel_shuffle as pixel_shuffle, unpixel_shuffle as unpixel_shuffle
    from .manifold import (
        riemannian_manifold_linear as riemannian_manifold_linear,
        riemannian_manifold_conv2d as riemannian_manifold_conv2d,
    )
    from .fourier import apply_fourier_mixing as apply_fourier_mixing
    from .complex import (
        complex_relu as complex_relu,
        complex_silu as complex_silu,
        complex_sigmoid as complex_sigmoid,
        mod_relu as mod_relu,
        mod_silu as mod_silu,
        mod_sigmoid as mod_sigmoid,
    )
    from .cv import (
        apply_canny as apply_canny,
        apply_elsd as apply_elsd,
        apply_hog as apply_hog,
        apply_hough as apply_hough,
        apply_lsd as apply_lsd,
        apply_shape_matching as apply_shape_matching,
        apply_sift as apply_sift,
        apply_slic as apply_slic,
        apply_template_matching as apply_template_matching,
    )
    from .clustering import (
        apply_dbscan as apply_dbscan,
        apply_kmeans as apply_kmeans,
        apply_peak_clustering as apply_peak_clustering,
        compute_dbscan as compute_dbscan,
        compute_kmeans as compute_kmeans,
        compute_peak_clustering as compute_peak_clustering,
    )
    from .engram import (
        apply_token_compression as apply_token_compression,
        build_ngram_indices as build_ngram_indices,
        lookup_ngram_embeddings as lookup_ngram_embeddings,
        make_ngram_salts as make_ngram_salts,
    )

_EXPORTS = {
    ".tensor_utils": ("prepare_input_tensor",),
    ".meta": ("is_exporting",),
    ".filters": ("get_gaussian_kernel_2d", "gaussian_blur_2d", "compute_image_gradients"),
    ".color": ("rgb_to_gray", "rgb_to_lab"),
    ".nms": ("nms_2d_suppression", "nms_2d_peaks"),
    ".math": ("angle_diff", "solve_3x3", "l2_hys_normalize"),
    ".attention": ("AttentionOutput", "apply_attention", "validate_chunk_attention_params"),
    ".value_residual": ("ValueResidualState",),
    ".scan": (
        "parallel_scan",
        "parallel_scan_reference",
        "linear_recurrence_scan",
        "linear_recurrence_scan_reference",
    ),
    ".bio": (
        "anti_hebbian_update",
        "bcm_update",
        "covariance_update",
        "eligibility_trace_update",
        "hebbian_update",
        "instar_update",
        "local_error_driven_update",
        "oja_update",
        "rate_based_stdp_update",
        "reward_modulated_hebbian_update",
        "synaptic_scaling_update",
        "vogels_sprekeler_update",
    ),
    ".pixelshuffle": ("pixel_shuffle", "unpixel_shuffle"),
    ".manifold": ("riemannian_manifold_linear", "riemannian_manifold_conv2d"),
    ".fourier": ("apply_fourier_mixing",),
    ".complex": (
        "complex_relu",
        "complex_silu",
        "complex_sigmoid",
        "mod_relu",
        "mod_silu",
        "mod_sigmoid",
    ),
    ".cv": (
        "apply_canny",
        "apply_elsd",
        "apply_hog",
        "apply_hough",
        "apply_lsd",
        "apply_shape_matching",
        "apply_sift",
        "apply_slic",
        "apply_template_matching",
    ),
    ".clustering": (
        "apply_dbscan",
        "apply_kmeans",
        "apply_peak_clustering",
        "compute_dbscan",
        "compute_kmeans",
        "compute_peak_clustering",
    ),
    ".engram": (
        "apply_token_compression",
        "build_ngram_indices",
        "lookup_ngram_embeddings",
        "make_ngram_salts",
    ),
}

__all__ = [name for names in _EXPORTS.values() for name in names]
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
