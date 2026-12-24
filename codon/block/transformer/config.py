'''
Composable configuration for Transformer decoder layers ("DIY" layer).

A decoder layer is described by a flat :class:`DecoderLayerConfig` (a
``codon.config`` configclass): geometry plus names and keyword arguments for
the attention / feed-forward / normalization / residual building blocks.
The actual module construction and the registries live in
:mod:`codon.block.transformer.builders`.

Example::

    from codon.block.transformer import DecoderLayerConfig

    cfg = DecoderLayerConfig(
        model_dim=64, num_heads=4, num_kv_heads=2, dropout=0.0,
        attn='mha', attn_kwargs={'bias': True},
        ffn='swiglu', ffn_kwargs={'dropout': 0.1},
        norm='pre', norm_type='rmsnorm', residual='add', residual_scale=0.5,
    )
    cfg.save_json('layer.json')
    restored = DecoderLayerConfig.load_json('layer.json')
'''
from typing import Any, Dict, Optional, Union

from codon.config import configclass, field


def _plain_kwargs(value: Any) -> Dict[str, Any]:
    '''Return kwargs as a plain dict (BasicConfig nodes recurse to plain dicts).'''
    if value is None:
        return {}
    if hasattr(value, 'to_dict'):
        return dict(value.to_dict())
    return dict(value)


@configclass
class DecoderLayerConfig:
    '''
    Everything that defines a single Transformer decoder layer.

    Args:
        model_dim (int): Hidden dimension.
        num_heads (int): Number of attention heads.
        num_kv_heads (int): Number of KV heads (GQA).
        dropout (float): Default dropout probability for submodules.
        attn (str): Registered attention name (``'mha'``, ``'fourier'``, ...).
        attn_kwargs (Dict[str, Any]): Extra keyword arguments for the attention module.
        ffn (Optional[str]): Registered feed-forward name (``'mlp'``, ``'gated'``,
            ``'swiglu'``, ``'moe'``, ...). ``None`` builds no feed-forward module.
        ffn_kwargs (Dict[str, Any]): Extra keyword arguments for the feed-forward module.
        norm (str): ``'pre'`` (norm before each sublayer) or ``'post'`` (norm after each residual add).
        norm_type (str): Registered normalization type (``'rmsnorm'``, ``'layernorm'``, ...).
        residual (str): ``'add'`` / any registered residual name, or ``'parallel'`` for the
            parallel-residual topology (attention and feed-forward both read the same normalized
            input and their updates are summed before a single residual add; pre-norm only), or a
            registered stateful residual topology such as ``'hyper'`` (Hyper-Connections) or
            ``'attn_res'`` (Attention Residuals); stateful topologies support ``norm='pre'`` only.
        residual_kwargs (Dict[str, Any]): Keyword arguments for the residual topology, e.g.
            ``{'num_streams': 4, 'dynamic': True}`` for ``'hyper'`` or ``{'block_size': 2}``
            for ``'attn_res'``.
        residual_scale (float): Multiplier applied to the combined residual update.
        attn_dropout (bool): Apply dropout to the attention output.
        ffn_dropout (bool): Apply dropout to the feed-forward output.
        idx (Union[int, str], optional): Layer identifier.
    '''
    model_dim: int = 1024
    num_heads: int = 16
    num_kv_heads: int = 4
    dropout: float = 0.1
    attn: str = 'mha'
    attn_kwargs: Dict[str, Any] = field(default_factory=dict)
    ffn: Optional[str] = 'swiglu'
    ffn_kwargs: Dict[str, Any] = field(default_factory=dict)
    norm: str = 'pre'
    norm_type: str = 'rmsnorm'
    residual: str = 'add'
    residual_kwargs: Dict[str, Any] = field(default_factory=dict)
    residual_scale: float = 1.0
    attn_dropout: bool = True
    ffn_dropout: bool = False
    idx: Union[int, str, None] = None

    def __post_init__(self):
        self.attn = str(self.attn).lower()
        self.ffn = None if self.ffn is None else str(self.ffn).lower()
        self.norm = str(self.norm).lower()
        if self.norm not in ('pre', 'post'):
            raise ValueError(f"Unsupported norm placement: {self.norm}. Choose 'pre' or 'post'.")
        self.norm_type = str(self.norm_type).lower()
        self.residual = str(self.residual).lower()
        self.residual_kwargs = _plain_kwargs(self.residual_kwargs)
        self.attn_dropout = bool(self.attn_dropout)
        self.ffn_dropout = bool(self.ffn_dropout)
        if self.residual == 'parallel' and self.norm == 'post':
            raise ValueError("residual='parallel' only supports norm='pre'")
        if self.residual in ('hyper', 'hc', 'attn_res', 'attnres') and self.norm != 'pre':
            raise ValueError(f"residual={self.residual!r} only supports norm='pre'")

    def to_dict(self) -> Dict[str, Any]:
        return {
            'model_dim': self.model_dim,
            'num_heads': self.num_heads,
            'num_kv_heads': self.num_kv_heads,
            'dropout': self.dropout,
            'attn': self.attn,
            'attn_kwargs': _plain_kwargs(self.attn_kwargs),
            'ffn': self.ffn,
            'ffn_kwargs': _plain_kwargs(self.ffn_kwargs),
            'norm': self.norm,
            'norm_type': self.norm_type,
            'residual': self.residual,
            'residual_kwargs': _plain_kwargs(self.residual_kwargs),
            'residual_scale': self.residual_scale,
            'attn_dropout': self.attn_dropout,
            'ffn_dropout': self.ffn_dropout,
            'idx': self.idx,
        }

    def build_stack(
        self,
        num_layers: Optional[int] = None,
        *,
        final_norm: Union[bool, Any] = True,
        gradient_checkpointing: bool = False,
        engram_config: Optional[Any] = None,
        engram_layers=(),
    ):
        '''Build a :class:`~codon.block.Stack` from this layer config.

        Convenience wrapper around :func:`build_decoder_stack`. For a single config,
        pass ``num_layers`` (a ``None`` value means one layer here for the common
        ``cfg.build_stack(6)`` pattern).

        Example::

            cfg = DecoderLayerConfig(model_dim=256, num_heads=4, num_kv_heads=2)
            stack = cfg.build_stack(6, engram_config=engram_cfg, engram_layers=(2,))

        Args:
            num_layers: Number of decoder layers. Defaults to 1.
            final_norm: ``True`` (default), ``False``, ``None`` or a final ``nn.Module``.
            gradient_checkpointing: Forwarded to :class:`~codon.block.Stack`.
            engram_config: Optional :class:`~codon.block.engram.EngramConfig`.
            engram_layers: Decoder-layer indices after which to insert Engram blocks.
        '''
        from .stack import build_decoder_stack
        return build_decoder_stack(
            self,
            num_layers=1 if num_layers is None else num_layers,
            final_norm=final_norm,
            gradient_checkpointing=gradient_checkpointing,
            engram_config=engram_config,
            engram_layers=engram_layers,
        )


def attention_kwargs_from_legacy(
    attn_type: str = 'multihead',
    *,
    use_qk_norm: bool = True,
    use_attn_gate: bool = False,
    attn_bias: bool = False,
    attn_fuse_qkv: Union[bool, str] = False,
    use_triton: bool = False,
    dropout: float = 0.1,
) -> Dict[str, Any]:
    '''Translate legacy ``_TransformerDecoder`` attention kwargs into builder kwargs.'''
    key = str(attn_type).lower()
    if key in ('multihead', 'mha'):
        fuse_qkv = attn_fuse_qkv if isinstance(attn_fuse_qkv, str) else bool(attn_fuse_qkv)
        return {
            'use_qk_norm': use_qk_norm,
            'use_gate': use_attn_gate,
            'dropout': dropout,
            'is_causal': True,
            'bias': attn_bias,
            'fuse_qkv': fuse_qkv,
            'use_triton': use_triton,
        }
    return {}


@configclass
class EncoderConfig(DecoderLayerConfig):
    '''
    Configuration for a bidirectional Transformer encoder.

    Builds on :class:`DecoderLayerConfig` (geometry plus attention /
    feed-forward / norm / residual building blocks) and adds the stack-level
    fields. Encoder attention defaults to bidirectional (``is_causal=False``);
    set ``is_causal=True`` for a causal encoder or override per attention
    module with ``attn_kwargs['is_causal']``.

    Example::

        from codon.block.transformer import EncoderConfig
        from codon.block import TransformerEncoder

        cfg = EncoderConfig(model_dim=256, num_heads=4, num_layers=6,
                            attn='mha', attn_kwargs={'bias': True})
        enc = TransformerEncoder(config=cfg)
    '''
    num_layers: int = 6
    final_norm: bool = True
    gradient_checkpointing: bool = False
    is_causal: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.num_layers = int(self.num_layers)
        if self.num_layers < 1:
            raise ValueError(f'num_layers must be >= 1, got {self.num_layers}')
        self.final_norm = bool(self.final_norm)
        self.gradient_checkpointing = bool(self.gradient_checkpointing)
        self.is_causal = bool(self.is_causal)

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data.update({
            'num_layers': self.num_layers,
            'final_norm': self.final_norm,
            'gradient_checkpointing': self.gradient_checkpointing,
            'is_causal': self.is_causal,
        })
        return data
