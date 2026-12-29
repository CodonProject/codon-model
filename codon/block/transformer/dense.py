'''Dense (MLP / SwiGLU) Transformer decoder layer.'''
from typing import Optional, Union
import torch.nn as nn

from .config import (
    DecoderLayerConfig,
    attention_kwargs_from_legacy,
)
from .base import _TransformerDecoder


class TransformerDenseDecoder(_TransformerDecoder):
    '''
    Transformer Decoder layer with a dense MLP feed-forward network.

    Attributes:
        mlp (MLP): Multi-layer perceptron module (unless a different config is passed).
    '''
    def __init__(
        self,
        model_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        mlp_ratio: float = 4.0,
        use_mlp_gate: bool = False,
        use_qk_norm: bool = True,
        use_attn_gate: bool = False,
        attn_type: str = 'multihead',
        use_swiglu: bool = False,
        dropout: float = 0.1,
        attn_bias: bool=False,
        mlp_bias: bool=False,
        idx: Union[int, str] = None,
        attn_fuse_qkv: Union[bool, str] = False,
        use_triton: bool = False,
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
        Initializes the TransformerDenseDecoder.

        Args:
            model_dim (int, optional): Model dimension. Defaults to 1024.
            num_heads (int, optional): Number of attention heads. Defaults to 16.
            num_kv_heads (int, optional): Number of KV heads for GQA. Defaults to 4.
            mlp_ratio (float, optional): Ratio of MLP hidden dimension to model dimension. Defaults to 4.0.
            use_mlp_gate (bool, optional): Whether to use gating in MLP. Defaults to False.
            use_qk_norm (bool, optional): Whether to apply RMSNorm to queries and keys. Defaults to True.
            use_attn_gate (bool, optional): Whether to apply gating to attention output. Defaults to False.
            attn_type (str, optional): Legacy attention type selector. Defaults to 'multihead'.
            use_swiglu (bool, optional): Use the fused SwiGLU MLP. Defaults to False.
            dropout (float, optional): Dropout probability. Defaults to 0.1.
            attn_bias (bool, optional): Whether attention projections use bias. Defaults to False.
            mlp_bias (bool, optional): Whether MLP linear layers use bias. Defaults to False.
            idx (Union[int, str], optional): Layer identifier. Defaults to None.
            attn_fuse_qkv (Union[bool, str], optional): Passed to MultiHeadAttention as ``fuse_qkv``.
            use_triton (bool, optional): Enable Triton GQA kernels in the MultiHeadAttention branch. Defaults to False.
            config (Optional[DecoderLayerConfig], optional): Full layer configuration. When given it takes
                precedence over all legacy building-block arguments.
            ffn (Optional[str or nn.Module], optional): Feed-forward kind override (``'mlp'``/
                ``'gated'``/``'swiglu'``/``'moe'``...) or a ready-made ``nn.Module``; defaults to
                the legacy ``use_swiglu``/``mlp_ratio`` wiring.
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
            elif use_swiglu:
                # Keep legacy MLP.SwiGLU(model_dim) exactly: hidden auto, no bias, no dropout.
                ffn_name = 'swiglu'
                ffn_cfg_kwargs = {'hidden_features': None, 'bias': False, 'dropout': 0.0}
            else:
                ffn_name = 'mlp'
                ffn_cfg_kwargs = {
                    'mlp_ratio': mlp_ratio,
                    'use_gate': use_mlp_gate,
                    'bias': mlp_bias,
                    'dropout': dropout,
                }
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
