from typing import Any, Optional

from codon.config import field, configclass
from codon.pipeline.config import CheckpointMixin, CompileMixin, OptimizerMixin


@configclass
class AudioConfig(CompileMixin, CheckpointMixin, OptimizerMixin):
    '''Shared configuration for audio training pipelines.'''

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
    sample_rate: int = field(default=16000)
    duration: float = field(default=1.0, description='Training clip duration in seconds.')
    num_workers: int = field(default=0)
    persistent_workers: bool = field(default=True)
    prefetch_factor: int = field(default=2)
    batch_size: int = field(default=16)
    eval_every_epochs: Optional[int] = field(default=None)


@configclass
class AudioAutoencoderConfig(AudioConfig):
    sample_rate: int = field(default=44100)
    duration: float = field(default=1.0)
    autoencoder_type: str = field(
        default='dac', description="Audio autoencoder family ('dac' or 'causal_audio_vae')."
    )
    model_kwargs: Any = field(default_factory=dict)
    recon_loss: str = field(default='l1', description="Reconstruction loss: 'l1', 'l2' or 'mse'.")
    spectral_weight: float = field(default=0.0, description="Multi-resolution STFT loss weight.")
    recon_weight: float = field(default=1.0)
    quant_weight: float = field(default=1.0)


@configclass
class AudioClassificationConfig(AudioConfig):
    sample_rate: int = field(default=16000)
    duration: float = field(default=30.0)
    encoder: str = field(
        default='whisper_tiny',
        description="Audio encoder family: 'whisper_tiny' or 'ecapa_tdnn'.",
    )
    encoder_kwargs: Any = field(default_factory=dict)
    num_classes: Optional[int] = field(default=None)
    feature_dim: Optional[int] = field(default=None)
    dropout: float = field(default=0.0)
    classifier_head: str = field(
        default='linear',
        description="Classification head: 'linear', 'cosine' or 'aam' (AAM-Softmax).",
    )
    aam_margin: float = field(default=0.2)
    aam_scale: float = field(default=30.0)
    pretrained: bool = field(default=False)
    num_mel_bins: int = field(default=80)
    max_frames: int = field(default=3000)
    n_fft: int = field(default=400)
    hop_length: int = field(default=160)


@configclass
class AudioDiffusionConfig(AudioConfig):
    sample_rate: int = field(default=44100)
    duration: float = field(default=1.0)
    mode: str = field(default='latent', description="'latent' operates on DAC latents, 'waveform' on raw audio.")
    diffusion_type: str = field(default='ddpm', description="'ddpm' or 'flow'.")
    patch_size: int = field(default=2)
    num_classes: Optional[int] = field(default=None)
    class_dropout_prob: float = field(default=0.1)
    autoencoder_type: str = field(default='dac')
    autoencoder_kwargs: Any = field(default_factory=dict)
    dit_kwargs: Any = field(default_factory=dict)
    num_train_timesteps: int = field(default=1000)
    beta_schedule: str = field(default='linear')
    beta_start: float = field(default=1e-4)
    beta_end: float = field(default=0.02)
    time_scale: Optional[float] = field(default=None)
    repa_weight: float = field(default=0.0)
    repa_depth: int = field(default=4)
    repa_encoder: str = field(default='whisper_tiny')
    repa_pretrained: bool = field(default=False)
    repa_encoder_kwargs: Any = field(default_factory=dict)
    repa_projector_dim: int = field(default=2048)
    repa_num_mel_bins: int = field(default=80)
    repa_n_fft: int = field(default=400)
    repa_hop_length: int = field(default=160)
    latent_scaling_factor: Optional[float] = field(default=None)
    eval_guidance_scale: float = field(default=2.0)
    eval_num_steps: int = field(default=50)
    eval_num_samples: int = field(default=4)
