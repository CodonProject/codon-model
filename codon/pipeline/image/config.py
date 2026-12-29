from typing import Any, Optional

from codon.config import field, configclass
from codon.pipeline.config import CheckpointMixin, CompileMixin, OptimizerMixin


@configclass
class ImageConfig(CompileMixin, CheckpointMixin, OptimizerMixin):
    '''Shared configuration for image training pipelines.'''

    compiled: bool = field(default=False, description='Compile the main model forward.')
    learning_rate: float = field(default=3e-4)
    weight_decay: float = field(default=0.05)
    beta1: float = field(default=0.9)
    beta2: float = field(default=0.999)
    eps: float = field(default=1e-8)
    grad_clip_norm: float = field(default=1.0)
    min_lr_ratio: float = field(default=0.1)
    warmup_steps: Optional[int] = field(default=None)
    max_steps: Optional[int] = field(default=None)
    grad_accum_steps: int = field(default=1)
    use_ema: bool = field(default=True)
    ema_decay: float = field(default=0.999)
    eval_use_ema: bool = field(default=True)
    ckpt_dir: str = field(default='./ckpt')
    use_progress: bool = field(default=True)
    device: Optional[str] = field(default=None)
    seed: Optional[int] = field(default=None)
    image_size: int = field(default=224)
    value_range: str = field(default='-11', description="Image value range: '-11' for [-1, 1] or '01' for [0, 1].")
    num_workers: int = field(default=0)
    persistent_workers: bool = field(default=True)
    prefetch_factor: int = field(default=2)
    batch_size: int = field(default=32)
    eval_every_epochs: Optional[int] = field(default=None)


@configclass
class ImageClassificationConfig(ImageConfig):
    backbone: str = field(default='resnet', description="Backbone family: 'resnet', 'convnext', 'mobilenetv3' or 'dinov3'.")
    num_classes: Optional[int] = field(default=None)
    backbone_kwargs: Any = field(default_factory=dict)
    feature_dim: Optional[int] = field(default=None)
    dropout: float = field(default=0.0)


@configclass
class ImageAutoencoderConfig(ImageConfig):
    value_range: str = field(default='01')
    autoencoder_type: str = field(default='motif_v1')
    model_kwargs: Any = field(default_factory=dict)
    recon_loss: str = field(default='l1')
    recon_weight: float = field(default=1.0)
    quant_weight: float = field(default=1.0)
    perceptual_weight: float = field(default=0.0)
    perceptual_vgg: bool = field(default=True)
    perceptual_alex: bool = field(default=False)
    perceptual_lpips: bool = field(default=False)
    adv_weight: float = field(default=0.1)
    disc_hidden_dim: int = field(default=64)
    disc_num_layers: int = field(default=3)


@configclass
class ImageDiffusionConfig(ImageConfig):
    value_range: str = field(default='-11')
    mode: str = field(default='pixel', description="'pixel' operates on images, 'latent' on dense autoencoder latents.")
    in_channels: int = field(default=3)
    patch_size: int = field(default=2)
    num_classes: Optional[int] = field(default=None)
    class_dropout_prob: float = field(default=0.1)
    autoencoder_type: str = field(default='motif_v1')
    autoencoder_kwargs: Any = field(default_factory=dict)
    dit_kwargs: Any = field(default_factory=dict)
    diffusion_type: str = field(default='ddpm', description="'ddpm' or 'flow'.")
    num_train_timesteps: int = field(default=1000)
    beta_schedule: str = field(default='linear')
    beta_start: float = field(default=1e-4)
    beta_end: float = field(default=0.02)
    time_scale: Optional[float] = field(default=None)
    repa_weight: float = field(default=0.0)
    repa_depth: int = field(default=8)
    repa_encoder: str = field(default='dinov3')
    repa_encoder_kwargs: Any = field(default_factory=dict)
    repa_projector_dim: int = field(default=2048)
    latent_scaling_factor: Optional[float] = field(default=None)
    eval_guidance_scale: float = field(default=2.0)
    eval_num_steps: int = field(default=50)
    eval_num_samples: int = field(default=4)
