'''Mixture-of-Experts Transformer decoder layer.'''
from typing import Optional, Union
import torch.nn as nn

from .config import (
    DecoderLayerConfig,
    attention_kwargs_from_legacy,
)
from .base import _TransformerDecoder


class TransformerMoEDecoder(_TransformerDecoder):
    '''
    Transformer Decoder layer with a Mixture-of-Experts (MoE) feed-forward network.

    Attributes:
        moe (MoE): Mixture-of-Experts module (or ParallelMoE when ``ep_group`` is set).
    '''
    def __init__(
        self,
        model_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        top_k: int = 2,
        num_experts: int = 8,
        num_shared_experts: int = 0,
        use_aux_loss: bool = False,
        use_expert_gate: bool = False,
        use_qk_norm: bool = True,
        use_attn_gate: bool = False,
        attn_type: str = 'multihead',
        dropout: float = 0.1,
        attn_bias: bool=False,
        idx: Union[int, str] = None,
        attn_fuse_qkv: Union[bool, str] = False,
        use_triton: bool = False,
        ep_group=None,
        mlp_ratio: Optional[float] = None,
        use_swiglu: bool = False,
        mlp_bias: bool = True,
        mlp_dropout: float = 0.1,
        config: Optional[DecoderLayerConfig] = None,
        ffn: Optional[Union[str, nn.Module]] = None,
        ffn_kwargs: Optional[dict] = None,
        attn: Optional[Union[str, nn.Module]] = None,
        attn_kwargs: Optional[dict] = None,
        norm: str = 'pre',
        norm_type: str = 'rmsnorm',
        residual: str = 'add',
        residual_scale: float = 1.0,
        attn_dropout: bool = True,
        ffn_dropout: bool = False,
        residual_kwargs: Optional[dict] = None,
    ):
        '''
        Initializes the TransformerMoEDecoder.

        Args:
            model_dim (int, optional): Model dimension. Defaults to 1024.
            num_heads (int, optional): Number of attention heads. Defaults to 16.
            num_kv_heads (int, optional): Number of KV heads for GQA. Defaults to 4.
            top_k (int, optional): Number of experts to select per token. Defaults to 2.
            num_experts (int, optional): Total number of experts. Defaults to 8.
            num_shared_experts (int, optional): Number of shared experts. Defaults to 0.
            use_aux_loss (bool, optional): Whether to compute auxiliary loss for load balancing. Defaults to False.
            use_expert_gate (bool, optional): Whether experts use Gated MLP. Defaults to False.
            use_qk_norm (bool, optional): Whether to apply RMSNorm to queries and keys. Defaults to True.
            use_attn_gate (bool, optional): Whether to apply gating to attention output. Defaults to False.
            attn_type (str, optional): Legacy attention type selector. Defaults to 'multihead'.
            dropout (float, optional): Attention/decoder dropout probability. Defaults to 0.1.
            attn_bias (bool, optional): Whether attention projections use bias. Defaults to False.
            idx (Union[int, str], optional): Layer identifier. Defaults to None.
            attn_fuse_qkv (Union[bool, str], optional): Passed to MultiHeadAttention as ``fuse_qkv``.
            use_triton (bool, optional): Enable Triton GQA kernels in the MultiHeadAttention branch. Defaults to False.
            ep_group (optional): Expert-parallel process group.
            mlp_ratio (Optional[float], optional): Expert hidden dim ratio. ``None`` keeps the MoE default
                (``model_dim * 4``). Defaults to None.
            use_swiglu (bool, optional): Use fused gate_up_proj SwiGLU experts. Defaults to False.
            mlp_bias (bool, optional): Whether expert linear layers use bias. Defaults to True.
            mlp_dropout (float, optional): Expert dropout probability. Defaults to 0.1.
            config (Optional[DecoderLayerConfig], optional): Full layer configuration. When given it takes
                precedence over all legacy building-block arguments.
            ffn (Optional[str or nn.Module], optional): Feed-forward kind override or a ready-made
                ``nn.Module``; defaults to ``'moe'`` built from the legacy MoE arguments.
            ffn_kwargs (Optional[dict], optional): Extra feed-forward kwargs (used with ``ffn``).
            attn (Optional[str or nn.Module], optional): Attention kind (overrides ``attn_type``)
                or a ready-made ``nn.Module``.
            attn_kwargs (Optional[dict], optional): Extra attention kwargs merged over the defaults.
            norm (str, optional): ``'pre'`` or ``'post'`` norm placement. Defaults to ``'pre'``.
            norm_type (str, optional): Registered normalization type. Defaults to ``'rmsnorm'``.
            residual (str, optional): Residual function name or ``'parallel'``. Defaults to ``'add'``.
            residual_scale (float, optional): Multiplier applied to the residual update. Defaults to 1.0.
            attn_dropout (bool, optional): Apply dropout to the attention output. Defaults to True.
            ffn_dropout (bool, optional): Apply dropout to the feed-forward output. Defaults to False.
            residual_kwargs (Optional[dict], optional): Keyword arguments for a stateful residual
                topology (``residual='hyper'``/``'attn_res'``). Defaults to None.
        '''
        if config is None and (isinstance(attn, nn.Module) or isinstance(ffn, nn.Module)):
            super().__init__(
                model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
                use_qk_norm=use_qk_norm, use_attn_gate=use_attn_gate, dropout=dropout,
                attn_type=attn_type, attn_bias=attn_bias, idx=idx,
                attn_fuse_qkv=attn_fuse_qkv, use_triton=use_triton,
                ffn=ffn, attn=attn, attn_kwargs=attn_kwargs, ffn_kwargs=ffn_kwargs,
                norm=norm, norm_type=norm_type, residual=residual,
                residual_scale=residual_scale, attn_dropout=attn_dropout,
                ffn_dropout=ffn_dropout, residual_kwargs=residual_kwargs,
            )
            return
        if config is None:
            model_dim = 1024 if model_dim is None else model_dim
            num_heads = 16 if num_heads is None else num_heads
            num_kv_heads = 4 if num_kv_heads is None else num_kv_heads
            if ffn is not None:
                ffn_name = ffn
                ffn_cfg_kwargs = dict(ffn_kwargs or {})
            else:
                ffn_name = 'moe'
                ffn_cfg_kwargs = {
                    'top_k': top_k,
                    'num_experts': num_experts,
                    'num_shared_experts': num_shared_experts,
                    'use_aux_loss': use_aux_loss,
                    'use_gate': use_expert_gate,
                    'use_swiglu': use_swiglu,
                    'bias': mlp_bias,
                    'dropout': mlp_dropout,
                }
                if mlp_ratio is not None:
                    ffn_cfg_kwargs['hidden_features'] = int(model_dim * mlp_ratio)
                if ep_group is not None:
                    ffn_cfg_kwargs['ep_group'] = ep_group
            attn_name = attn if attn is not None else attn_type
            attn_defaults = attention_kwargs_from_legacy(
                attn_name,
                use_qk_norm=use_qk_norm,
                use_attn_gate=use_attn_gate,
                attn_bias=attn_bias,
                attn_fuse_qkv=attn_fuse_qkv,
                use_triton=use_triton,
                dropout=dropout,
            )
            if attn_kwargs:
                attn_defaults.update(attn_kwargs)
            config = DecoderLayerConfig(
                model_dim=model_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                dropout=dropout,
                attn=attn_name,
                attn_kwargs=attn_defaults,
                ffn=ffn_name,
                ffn_kwargs=ffn_cfg_kwargs,
                norm=norm,
                norm_type=norm_type,
                residual=residual,
                residual_scale=residual_scale,
                residual_kwargs=dict(residual_kwargs or {}),
                attn_dropout=attn_dropout,
                ffn_dropout=ffn_dropout,
                idx=idx,
            )
        super().__init__(config=config)
