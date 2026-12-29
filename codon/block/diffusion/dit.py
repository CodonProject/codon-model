import torch
import torch.nn as nn
from codon.base import BasicModel
from codon.block.attention.mha import MultiHeadAttention
from codon.block.mlp import MLP


class DiTBlock(BasicModel):
    '''
    Single-stream Diffusion Transformer block with adaLN-Zero conditioning.

    The global conditioning vector ``c`` ([B, model_dim], timestep + optional
    class / continuous conditioning) drives shift, scale and gate for
    self-attention, optional cross-attention and the MLP:

        h = norm(x) * (1 + scale) + shift
        x = x + gate * module(h)

    The last linear layer of ``adaLN_modulation`` is zero-initialized, so every
    block starts as the identity map (adaLN-Zero).

    Conditioning is orthogonal:
    - ``cond=None`` disables all modulation (plain pre-norm transformer block,
      useful for unit tests or unconditional ablations).
    - ``context`` provides cross-attention key/value tokens; ``context=None``
      skips the cross-attention branch entirely (its residual contribution is 0),
      which is the null context used by CFG.
    - ``context_keep`` is a per-sample scalar multiplier on the cross-attention
      output, used for per-sample context dropout during CFG training.
    '''

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        context_dim: int = None,
        mlp_act: str = 'gelu',
        use_swiglu: bool = False,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        qk_norm: bool = False,
        bias: bool = True,
        norm_eps: float = 1e-6,
        chunk_size: int = None,
        chunk_window_size: int = None,
        sink_chunks: int = 0,
    ):
        '''
        Args:
            model_dim (int): Hidden dimension.
            num_heads (int): Number of attention heads.
            mlp_ratio (float): MLP hidden dimension ratio.
            context_dim (int, optional): Input dim of cross-attention tokens;
                None disables cross-attention in the block.
            mlp_act (str): Activation for the standard MLP (default gelu).
            use_swiglu (bool): Use SwiGLU MLP instead of the standard MLP.
            dropout (float): Dropout for the MLP.
            attn_dropout (float): Dropout inside attention.
            qk_norm (bool): Apply per-head QK RMSNorm in attention.
            bias (bool): Bias of linear layers.
            norm_eps (float): LayerNorm epsilon.
            chunk_size (int, optional): Chunk size for chunk-wise causal
                self-attention. ``None`` disables chunking.
            chunk_window_size (int, optional): Chunk-level sliding window
                (maximum chunk distance; requires ``chunk_size``).
            sink_chunks (int): Number of initial chunks every query can always
                attend to (requires ``chunk_size``; default 0).
        '''
        super().__init__()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.context_dim = context_dim
        self.n_chunks = 9 if context_dim is not None else 6

        self.norm1 = nn.LayerNorm(model_dim, elementwise_affine=False, eps=norm_eps)
        self.attn = MultiHeadAttention(
            hidden_size=model_dim,
            num_heads=num_heads,
            use_qk_norm=qk_norm,
            use_gate=False,
            dropout=attn_dropout,
            bias=bias,
            is_causal=False,
            chunk_size=chunk_size,
            chunk_window_size=chunk_window_size,
            sink_chunks=sink_chunks,
        )

        if context_dim is not None:
            self.norm_context = nn.LayerNorm(model_dim, elementwise_affine=False, eps=norm_eps)
            self.cross_attn = MultiHeadAttention(
                hidden_size=model_dim,
                num_heads=num_heads,
                use_qk_norm=qk_norm,
                use_gate=False,
                dropout=attn_dropout,
                bias=bias,
                is_causal=False,
            )
            self.context_proj = (
                nn.Linear(context_dim, model_dim, bias=bias)
                if context_dim != model_dim else None
            )

        self.norm2 = nn.LayerNorm(model_dim, elementwise_affine=False, eps=norm_eps)
        hidden = int(model_dim * mlp_ratio)
        if use_swiglu:
            self.mlp = MLP.SwiGLU(
                model_dim,
                hidden_features=hidden,
                out_features=model_dim,
                bias=bias,
                dropout=dropout,
            )
        else:
            self.mlp = MLP(
                in_features=model_dim,
                hidden_features=hidden,
                out_features=model_dim,
                bias=bias,
                act_layer=mlp_act,
                dropout=dropout,
            )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_dim, self.n_chunks * model_dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor = None,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
        context_keep: torch.Tensor = None,
    ) -> torch.Tensor:
        '''
        Args:
            x (torch.Tensor): ``[B, N, model_dim]`` token sequence.
            cond (torch.Tensor, optional): ``[B, model_dim]`` global conditioning.
            context (torch.Tensor, optional): ``[B, L, context_dim]`` cross-attn tokens.
            context_mask (torch.Tensor, optional): ``[B, L]`` key padding mask
                (1 = keep, 0 = pad).
            context_keep (torch.Tensor, optional): ``[B]`` per-sample multiplier
                applied to the cross-attn output.

        Returns:
            torch.Tensor: ``[B, N, model_dim]``.
        '''
        if cond is None:
            params = [None] * self.n_chunks
        else:
            params = [p.unsqueeze(1) for p in self.adaLN_modulation(cond).chunk(self.n_chunks, dim=-1)]

        if self.context_dim is not None:
            (
                shift_msa, scale_msa, gate_msa,
                shift_ca, scale_ca, gate_ca,
                shift_mlp, scale_mlp, gate_mlp,
            ) = params
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = params
            shift_ca = scale_ca = gate_ca = None

        h = self.norm1(x)
        if shift_msa is not None:
            h = h * (1 + scale_msa) + shift_msa
        attn_out = self.attn(h).output
        if gate_msa is not None:
            attn_out = attn_out * gate_msa
        x = x + attn_out

        if self.context_dim is not None and context is not None:
            h = self.norm_context(x)
            if shift_ca is not None:
                h = h * (1 + scale_ca) + shift_ca
            ctx = self.context_proj(context) if self.context_proj is not None else context
            ca_out = self.cross_attn(
                h,
                kv_states=ctx,
                attention_mask=context_mask,
            ).output
            if context_keep is not None:
                ca_out = ca_out * context_keep.to(device=ca_out.device, dtype=ca_out.dtype).reshape(-1, 1, 1)
            if gate_ca is not None:
                ca_out = ca_out * gate_ca
            x = x + ca_out

        h = self.norm2(x)
        if shift_mlp is not None:
            h = h * (1 + scale_mlp) + shift_mlp
        mlp_out = self.mlp(h)
        if gate_mlp is not None:
            mlp_out = mlp_out * gate_mlp
        x = x + mlp_out
        return x


class FinalLayer(BasicModel):
    '''
    DiT output layer: non-affine LayerNorm + adaLN modulation + zero-initialized
    linear projection to patch pixels.

    The projected tokens still need to be reshaped (unpatchified) back to the
    spatial / temporal layout; the DiT model does that.
    '''

    def __init__(self, model_dim: int, out_features: int, norm_eps: float = 1e-6):
        '''
        Args:
            model_dim (int): Hidden dimension.
            out_features (int): Number of output values per token
                (patch volume x output channels).
            norm_eps (float): LayerNorm epsilon.
        '''
        super().__init__()
        self.model_dim = model_dim
        self.out_features = out_features
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False, eps=norm_eps)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_dim, 2 * model_dim),
        )
        self.linear = nn.Linear(model_dim, out_features)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        '''
        Args:
            x (torch.Tensor): ``[B, N, model_dim]``.
            cond (torch.Tensor, optional): ``[B, model_dim]`` global conditioning.

        Returns:
            torch.Tensor: ``[B, N, out_features]``.
        '''
        if cond is None:
            x = self.norm(x)
        else:
            shift, scale = self.adaLN_modulation(cond).chunk(2, dim=-1)
            x = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.linear(x)
