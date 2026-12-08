from codon.config import configclass


@configclass
class MotifChordConfig:
    # ===== language backbone =====
    vocab_size: int = 2**14
    model_dim: int = 768
    num_layers: int = 20
    num_heads: int = 8
    num_kv_heads: int = 2
    dropout: float = 0.1
    tie_weights: bool = True

    # ===== GDN specific =====
    gdn_head_k_dim: int = 64
    gdn_expand_v: float = 2.0

    # ===== Gated GQA specific =====
    use_attn_gate: bool = True

    # ===== Value Residual(ResFormer, arXiv:2410.17897) =====
    # V' = lambda1*V_1 + lambda2*V, families split by value geometry; the first layer of each family does not mix.
    # 'none' disables it; 'identity' lambda1=lambda2=0.5; 'constant' lambda1=lambda2=value_residual_lambda;
    # 'learnable' makes lambda1/lambda2 learnable, initialised to value_residual_init.
    value_residual: str = 'none'
    value_residual_lambda: float = 2.0
    value_residual_init: float = 0.5

    # ===== vision (DINOv3 ViT-B/16) =====
    vision_dim: int = 768
    vision_patch_size: int = 16
    vision_image_size: int = 224
    vision_num_tokens: int = 196   # (224/16)^2

    # ===== audio (Whisper Tiny) =====
    audio_dim: int = 384
    audio_num_mel_bins: int = 80
    audio_pool_stride: int = 8     # 30s → 187 token

    # ===== continuous-vector modalities (action / proprio / tactile placeholders of codon.j2) =====
    # The dimension must match the data: Session expands the pad by tensor rows, so this only sets the input width of the projection towers.
    action_dim: int = 7            # common: 6-DoF pose delta + 1 gripper dimension
    proprio_dim: int = 7           # joint angles / end-effector pose
    tactile_dim: int = 32          # tactile array readings
    vector_hidden_dim: int = 0     # 0 means use model_dim