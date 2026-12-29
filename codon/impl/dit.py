from typing import List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel
from collections.abc import Sequence as SequenceABC
from codon.block.embedding import TimestepMLPEmbedding
from codon.block.diffusion import (
    ConditionEmbedder,
    DiTBlock,
    FinalLayer,
)


def _sincos_1d(length: int, dim: int, device, dtype) -> torch.Tensor:
    '''1D sinusoidal positional embedding of shape [length, dim].'''
    half = dim // 2
    if half > 0:
        freqs = torch.arange(half, device=device, dtype=torch.float32) / half
        omega = 1.0 / (10000.0 ** freqs)
        pos = torch.arange(length, device=device, dtype=torch.float32)
        angles = pos[:, None] * omega[None, :]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    else:
        emb = torch.zeros(length, 0, device=device, dtype=torch.float32)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros(length, 1, device=device, dtype=torch.float32)], dim=-1)
    return emb[:, :dim].to(dtype)


def _sincos_2d(grid_h: int, grid_w: int, dim: int, device, dtype) -> torch.Tensor:
    '''2D sinusoidal positional embedding of shape [grid_h * grid_w, dim].'''
    dim_h = dim // 2
    dim_w = dim - dim_h
    emb_h = _sincos_1d(grid_h, dim_h, device, dtype)  # [grid_h, dim_h]
    emb_w = _sincos_1d(grid_w, dim_w, device, dtype)  # [grid_w, dim_w]
    emb_h = emb_h[:, None, :].expand(grid_h, grid_w, dim_h)
    emb_w = emb_w[None, :, :].expand(grid_h, grid_w, dim_w)
    return torch.cat([emb_h, emb_w], dim=-1).reshape(grid_h * grid_w, dim)


class DiT(BasicModel):
    '''
    Diffusion Transformer (DiT) with adaLN-Zero conditioning, supporting both
    image (``[B, C, H, W]``) and audio (``[B, C, T]``) 2D/1D tensors.

    This is a pure denoising model: sampling (DDPM / DDIM / flow matching + CFG)
    lives in :mod:`codon.sampler`. ``forward`` takes a noisy input and returns
    the predicted noise (or velocity, depending on the sampler) with the same
    spatial shape as the input. With ``learn_sigma=True`` the output has
    ``2 * out_channels`` channels; the first ``out_channels`` are the prediction
    and the rest are the predicted variance logits, split by the sampler.

    Conditioning is orthogonal (see :class:`codon.block.diffusion.ConditionEmbedder`
    and :class:`codon.block.diffusion.DiTBlock`):
    - ``t`` (required): timestep / continuous flow time -> sinusoidal + MLP.
    - ``y`` (optional, class id): class embedding with a learned null token.
    - ``cond`` (optional, ``[B, global_cond_dim]``): global vector projection.
    - ``context`` (optional, ``[B, L, context_dim]``): cross-attention tokens
      (e.g. text features) with optional padding ``context_mask`` (1 = keep).
    ``drop_condition=True`` routes every optional source to its null value and
    is the unconditional branch used by CFG.
    '''

    def __init__(
        self,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        in_channels: int = 4,
        out_channels: Optional[int] = None,
        input_dim: int = 2,
        patch_size: Union[int, Sequence[int]] = 2,
        mlp_ratio: float = 4.0,
        num_classes: Optional[int] = None,
        class_dropout_prob: float = 0.0,
        global_cond_dim: Optional[int] = None,
        cond_dropout_prob: float = 0.0,
        context_dim: Optional[int] = None,
        context_dropout_prob: float = 0.0,
        learn_sigma: bool = False,
        pos_embed: str = 'sincos',
        input_size: Optional[Union[int, Sequence[int]]] = None,
        max_length: Optional[int] = None,
        time_scale: float = 1.0,
        time_freq_dim: int = 256,
        time_max_period: int = 10000,
        mlp_act: str = 'gelu',
        use_swiglu: bool = False,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        qk_norm: bool = False,
        bias: bool = True,
        norm_eps: float = 1e-6,
        chunk_size: Optional[int] = None,
        chunk_window_size: Optional[int] = None,
        sink_chunks: int = 0,
    ):
        '''
        Args:
            hidden_size (int): Transformer hidden dimension.
            depth (int): Number of DiT blocks.
            num_heads (int): Number of attention heads.
            in_channels (int): Number of input channels.
            out_channels (int): Number of predicted channels per sample; defaults to in_channels.
            input_dim (int): 2 for images (Conv2d patchify), 1 for audio (Conv1d patchify).
            patch_size (int | Sequence[int]): Patch size (height, width for images; length for audio).
            mlp_ratio (float): MLP hidden dimension ratio.
            num_classes (int, optional): Number of classes for class conditioning.
            class_dropout_prob (float): Per-sample class dropout to the null token during training.
            global_cond_dim (int, optional): Input dim of a continuous global conditioning vector.
            cond_dropout_prob (float): Per-sample global-vector dropout during training.
            context_dim (int, optional): Input dim of cross-attention tokens; None disables cross-attention.
            context_dropout_prob (float): Per-sample context dropout during training.
            learn_sigma (bool): Predict per-channel variance logits (output has 2*out_channels channels).
            pos_embed (str): 'sincos' (dynamic), 'learned', or 'none'.
            input_size (int | Sequence[int], optional): Training image size, required for learned 2D pos embed.
            max_length (int, optional): Maximum token count for learned audio pos embed.
            time_scale (float): Scale for timestep before sinusoidal embedding
                (use ~1000 for flow times in [0, 1]).
            time_freq_dim (int): Sinusoidal feature dim fed to the time MLP.
            time_max_period (int): Maximum period of the sinusoidal embedding.
            mlp_act (str): Activation of the standard MLP.
            use_swiglu (bool): Use SwiGLU MLP in the blocks.
            dropout (float): MLP dropout.
            attn_dropout (float): Attention dropout.
            qk_norm (bool): Apply per-head QK RMSNorm in attention.
            bias (bool): Bias of linear/conv layers.
            norm_eps (float): LayerNorm epsilon.
            chunk_size (int, optional): Chunk size for chunk-wise causal
                self-attention (block-causal: tokens inside a chunk attend to
                each other and to earlier chunks). ``None`` disables chunking.
            chunk_window_size (int, optional): Chunk-level sliding window
                (maximum chunk distance; requires ``chunk_size``).
            sink_chunks (int): Number of initial chunks every query can always
                attend to (requires ``chunk_size``; default 0).
        '''
        super().__init__()

        if input_dim not in (1, 2):
            raise ValueError(f'input_dim must be 1 (audio) or 2 (image), got {input_dim}')
        if hidden_size % num_heads != 0:
            raise ValueError(
                f'hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})'
            )
        if pos_embed not in ('sincos', 'learned', 'none'):
            raise ValueError(f'pos_embed must be sincos/learned/none, got {pos_embed}')
        if class_dropout_prob > 0 and num_classes is None:
            raise ValueError('class_dropout_prob > 0 requires num_classes')
        if cond_dropout_prob > 0 and global_cond_dim is None:
            raise ValueError('cond_dropout_prob > 0 requires global_cond_dim')
        if context_dropout_prob > 0 and context_dim is None:
            raise ValueError('context_dropout_prob > 0 requires context_dim')

        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.input_dim = input_dim
        self.patch_size = patch_size
        self.learn_sigma = learn_sigma
        self.out_channels_total = self.out_channels * (2 if learn_sigma else 1)
        self.pos_embed = pos_embed
        self.num_classes = num_classes
        self.global_cond_dim = global_cond_dim
        self.context_dim = context_dim
        self.class_dropout_prob = class_dropout_prob
        self.cond_dropout_prob = cond_dropout_prob
        self.context_dropout_prob = context_dropout_prob

        if input_dim == 2:
            if isinstance(patch_size, Sequence):
                if len(patch_size) != 2:
                    raise ValueError(f'2D patch_size must be an int or (ph, pw), got {patch_size}')
                ph, pw = int(patch_size[0]), int(patch_size[1])
            else:
                ph = pw = int(patch_size)
            self.patch_h, self.patch_w = ph, pw
            self.patch_volume = ph * pw
            self.patch_embed = nn.Conv2d(in_channels, hidden_size, kernel_size=(ph, pw), stride=(ph, pw))
        else:
            if isinstance(patch_size, Sequence):
                if len(patch_size) != 1:
                    raise ValueError(f'1D patch_size must be an int or a 1-tuple, got {patch_size}')
                pt = int(patch_size[0])
            else:
                pt = int(patch_size)
            self.patch_t = pt
            self.patch_volume = pt
            self.patch_embed = nn.Conv1d(in_channels, hidden_size, kernel_size=pt, stride=pt)
        if self.patch_volume <= 0:
            raise ValueError('patch_size must be positive')

        self.time_embed = TimestepMLPEmbedding(
            model_dim=hidden_size,
            embed_dim=time_freq_dim,
            max_period=time_max_period,
            time_scale=time_scale,
        )
        self.condition_embedder = ConditionEmbedder(
            model_dim=hidden_size,
            num_classes=num_classes,
            global_cond_dim=global_cond_dim,
            class_dropout_prob=class_dropout_prob,
            cond_dropout_prob=cond_dropout_prob,
            bias=bias,
        )

        self.blocks = nn.ModuleList([
            DiTBlock(
                model_dim=hidden_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                context_dim=context_dim,
                mlp_act=mlp_act,
                use_swiglu=use_swiglu,
                dropout=dropout,
                attn_dropout=attn_dropout,
                qk_norm=qk_norm,
                bias=bias,
                norm_eps=norm_eps,
                chunk_size=chunk_size,
                chunk_window_size=chunk_window_size,
                sink_chunks=sink_chunks,
            ) for _ in range(depth)
        ])

        self.final_layer = FinalLayer(
            model_dim=hidden_size,
            out_features=self.patch_volume * self.out_channels_total,
            norm_eps=norm_eps,
        )

        # Learned positional embedding.
        self.pos_embed_param = None
        self.pos_grid = None
        if pos_embed == 'learned':
            if input_dim == 2:
                if input_size is None:
                    raise ValueError("pos_embed='learned' with input_dim=2 requires input_size")
                if isinstance(input_size, Sequence):
                    if len(input_size) != 2:
                        raise ValueError(f'input_size must be int or (H, W), got {input_size}')
                    h_in, w_in = int(input_size[0]), int(input_size[1])
                else:
                    h_in = w_in = int(input_size)
                if h_in % ph or w_in % pw:
                    raise ValueError(
                        f'input_size ({h_in}, {w_in}) must be divisible by patch_size ({ph}, {pw})'
                    )
                self.pos_grid = (h_in // ph, w_in // pw)
                n_tokens = self.pos_grid[0] * self.pos_grid[1]
            else:
                if max_length is None:
                    raise ValueError("pos_embed='learned' with input_dim=1 requires max_length")
                n_tokens = int(max_length)
            self.pos_embed_param = nn.Parameter(torch.zeros(1, n_tokens, hidden_size))
            nn.init.normal_(self.pos_embed_param, std=0.02)

        self._init_weights()
        # adaLN-Zero: re-zero the last linear of every adaLN modulation and the
        # final projection after the generic init above.
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ pos emb
    def _get_pos_embed(self, grid: Sequence[int], device, dtype) -> Optional[torch.Tensor]:
        '''Return positional embedding [1, N, hidden_size] for the given token grid.'''
        if self.pos_embed == 'none':
            return None
        if self.pos_embed == 'sincos':
            if self.input_dim == 2:
                pos = _sincos_2d(grid[0], grid[1], self.hidden_size, device, dtype)
            else:
                pos = _sincos_1d(grid[0], self.hidden_size, device, dtype)
            return pos.unsqueeze(0)
        # learned
        p = self.pos_embed_param
        if self.input_dim == 2:
            gh, gw = grid
            gh0, gw0 = self.pos_grid
            if (gh, gw) != (gh0, gw0):
                x = p.reshape(1, gh0, gw0, self.hidden_size).permute(0, 3, 1, 2)
                x = F.interpolate(x, size=(gh, gw), mode='bilinear', align_corners=False)
                p = x.permute(0, 2, 3, 1).reshape(1, gh * gw, self.hidden_size)
        else:
            (length,) = grid
            n0 = p.size(1)
            if length != n0:
                x = p.transpose(1, 2)
                x = F.interpolate(x, size=length, mode='linear', align_corners=False)
                p = x.transpose(1, 2)
        return p.to(device=device, dtype=dtype)

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        x: torch.Tensor,
        t: Union[int, float, torch.Tensor],
        y: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        context_keep: Optional[torch.Tensor] = None,
        drop_condition: bool = False,
        hidden_layer_indices: Optional[Union[int, Sequence[int]]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Union[torch.Tensor, List[torch.Tensor]]]]:
        '''
        Predict the denoising target for a noisy input ``x``.

        Args:
            x (torch.Tensor): ``[B, C, H, W]`` (image) or ``[B, C, T]`` (audio).
            t (int | float | torch.Tensor): Scalar or ``[B]`` timestep / time values.
            y (torch.Tensor, optional): ``[B]`` class ids.
            cond (torch.Tensor, optional): ``[B, global_cond_dim]`` continuous global conditioning.
            context (torch.Tensor, optional): ``[B, L, context_dim]`` cross-attention tokens.
            context_mask (torch.Tensor, optional): ``[B, L]`` cross-attn key mask (1 = keep, 0 = pad).
            context_keep (torch.Tensor, optional): ``[B]`` per-sample multiplier applied
                to the cross-attention output (overrides the internal context dropout).
            drop_condition (bool): Use the null conditioning for CFG (unconditional pass).
            hidden_layer_indices (int | Sequence[int], optional): 1-based indices of
                the DiT blocks whose output token features (``[B, N, hidden_size]``,
                after the block and before the final layer) should also be returned.
                ``None`` (default) returns only the model output. An int returns
                ``(output, hidden)``; a sequence returns ``(output, [hidden_i, ...])``
                in the requested order.

        Returns:
            torch.Tensor or tuple: Predicted noise / velocity (and variance logits
            if ``learn_sigma``) with the same spatial shape as ``x`` and
            ``out_channels_total`` channels. When ``hidden_layer_indices`` is
            provided, returns ``(output, hidden_states)`` as described above.
        '''
        if x.ndim != self.input_dim + 2:
            raise ValueError(
                f'Expected {self.input_dim + 2}D input for input_dim={self.input_dim}, '
                f'got shape {tuple(x.shape)}'
            )
        if x.size(1) != self.in_channels:
            raise ValueError(
                f'Expected {self.in_channels} input channels, got {x.size(1)}'
            )
        if context is not None and self.context_dim is None:
            raise ValueError('context was provided but this model has no cross-attention (context_dim is None)')

        if hidden_layer_indices is None:
            capture_indices = None
            single_capture = False
        else:
            if isinstance(hidden_layer_indices, int) and not isinstance(hidden_layer_indices, bool):
                capture_indices = (hidden_layer_indices,)
                single_capture = True
            elif isinstance(hidden_layer_indices, SequenceABC) and not isinstance(
                hidden_layer_indices, (str, bytes)
            ):
                capture_indices = tuple(hidden_layer_indices)
                single_capture = False
            else:
                raise TypeError(
                    'hidden_layer_indices must be an int or a sequence of ints, '
                    f'got {type(hidden_layer_indices).__name__}'
                )
            for idx in capture_indices:
                if isinstance(idx, bool) or not isinstance(idx, int):
                    raise TypeError(
                        f'hidden_layer_indices must contain ints, got {idx!r}'
                    )
                if idx < 1 or idx > len(self.blocks):
                    raise ValueError(
                        f'hidden_layer_indices must be in [1, {len(self.blocks)}], got {idx}'
                    )

        batch = x.size(0)
        device = x.device
        dtype = x.dtype
        orig_shape = x.shape[2:]

        # Zero-pad to a multiple of the patch size.
        if self.input_dim == 2:
            h, w = orig_shape
            pad_h = (self.patch_h - h % self.patch_h) % self.patch_h
            pad_w = (self.patch_w - w % self.patch_w) % self.patch_w
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h))
            tokens = self.patch_embed(x)  # [B, D, gh, gw]
            gh, gw = tokens.shape[2], tokens.shape[3]
            tokens = tokens.flatten(2).transpose(1, 2)  # [B, gh*gw, D]
            grid = (gh, gw)
        else:
            (length,) = orig_shape
            pad_t = (self.patch_t - length % self.patch_t) % self.patch_t
            if pad_t:
                x = F.pad(x, (0, pad_t))
            tokens = self.patch_embed(x)  # [B, D, t']
            nt = tokens.shape[2]
            tokens = tokens.transpose(1, 2)  # [B, t', D]
            grid = (nt,)

        # Positional embedding.
        pos = self._get_pos_embed(grid, device=device, dtype=dtype)
        if pos is not None:
            tokens = tokens + pos

        # Conditioning: t + optional class + optional global vector.
        t_emb = self.time_embed.get_embedding(t, batch_size=batch).to(device=device, dtype=dtype)
        cond_vec = self.condition_embedder(t_emb, y=y, cond=cond, drop=drop_condition)

        # Optional cross-attention context.
        if context is not None:
            if context.ndim != 3 or context.size(0) != batch or context.size(-1) != self.context_dim:
                raise ValueError(
                    f'context must be [B, L, {self.context_dim}] with B={batch}, '
                    f'got {tuple(context.shape)}'
                )
            context = context.to(device=device, dtype=dtype)
            if context_mask is not None:
                context_mask = context_mask.to(device=device)
                if context_mask.ndim != 2 or context_mask.shape != context.shape[:2]:
                    raise ValueError(
                        f'context_mask must be [B, L] matching context {tuple(context.shape[:2])}, '
                        f'got {tuple(context_mask.shape)}'
                    )
            if context_keep is None and self.training and self.context_dropout_prob > 0:
                context_keep = (
                    torch.rand(batch, device=device) >= self.context_dropout_prob
                ).to(dtype=dtype)
        if drop_condition:
            context = None
            context_mask = None
            context_keep = None

        captured = {}
        capture_set = set(capture_indices) if capture_indices is not None else None
        for layer_idx, block in enumerate(self.blocks, start=1):
            tokens = block(
                tokens,
                cond=cond_vec,
                context=context,
                context_mask=context_mask,
                context_keep=context_keep,
            )
            if capture_set is not None and layer_idx in capture_set:
                captured[layer_idx] = tokens

        out = self.final_layer(tokens, cond=cond_vec)  # [B, N, patch_volume * C_out]

        # Unpatchify and crop back to the original spatial size.
        c_out = self.out_channels_total
        if self.input_dim == 2:
            gh, gw = grid
            out = out.reshape(batch, gh, gw, self.patch_h, self.patch_w, c_out)
            out = out.permute(0, 5, 1, 3, 2, 4).contiguous()
            out = out.reshape(batch, c_out, gh * self.patch_h, gw * self.patch_w)
            out = out[..., :orig_shape[0], :orig_shape[1]]
        else:
            (nt,) = grid
            out = out.reshape(batch, nt, c_out, self.patch_t)
            out = out.permute(0, 2, 1, 3).contiguous()
            out = out.reshape(batch, c_out, nt * self.patch_t)
            out = out[..., :orig_shape[0]]
        if capture_indices is None:
            return out
        if single_capture:
            return out, captured[capture_indices[0]]
        return out, [captured[idx] for idx in capture_indices]
