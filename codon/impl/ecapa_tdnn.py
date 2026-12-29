from typing import Dict, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from codon.base import BasicModel

import os
import re

from codon.block.conv import ConvBlock, SERes2Block
from codon.block.pooling import AttentiveStatisticsPooling


def _resolve_channels(channels, num_blocks: int):
    '''Return (block_channels, default_mfa_channels) for int or sequence channels.'''
    if isinstance(channels, (tuple, list)):
        channel_list = [int(c) for c in channels]
        if len(channel_list) != num_blocks + 2:
            raise ValueError(
                f'channels sequence must have length num_blocks + 2 ({num_blocks + 2}), '
                f'got {len(channel_list)}'
            )
        return channel_list[:num_blocks + 1], channel_list[-1]
    value = int(channels)
    return [value] * (num_blocks + 1), value * num_blocks


class AAMSoftmax(BasicModel):
    '''Additive angular margin softmax classification head.

    When ``labels`` are provided during training the target angle is shifted
    by ``margin``; otherwise plain scaled cosine logits are returned. This
    head normalizes both embeddings and class weights.
    '''

    def __init__(self, in_features: int, out_features: int, margin: float = 0.2, scale: float = 30.0):
        super().__init__()
        in_features = int(in_features)
        out_features = int(out_features)
        if in_features <= 0 or out_features <= 0:
            raise ValueError('in_features and out_features must be positive')
        if float(margin) < 0:
            raise ValueError(f'margin must be >= 0, got {margin}')
        if float(scale) <= 0:
            raise ValueError(f'scale must be positive, got {scale}')
        self.in_features = in_features
        self.out_features = out_features
        self.margin = float(margin)
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.in_features:
            raise ValueError(
                f'AAMSoftmax expects [B, {self.in_features}] embeddings, got {tuple(embeddings.shape)}'
            )
        normalized_embeddings = F.normalize(embeddings, dim=-1)
        normalized_weight = F.normalize(self.weight, dim=-1)
        cosine = F.linear(normalized_embeddings, normalized_weight)
        if labels is not None:
            if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
                raise ValueError('labels must have shape [B]')
            labels = labels.long()
            if torch.any(labels < 0) or torch.any(labels >= self.out_features):
                raise ValueError(f'labels must be in [0, {self.out_features - 1}]')
        if labels is not None and self.margin > 0:
            with torch.no_grad():
                one_hot = F.one_hot(labels, num_classes=self.out_features).to(dtype=cosine.dtype)
            target_cos = cosine.gather(1, labels.unsqueeze(1))
            theta = torch.acos(target_cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
            target_shifted = torch.cos(theta + self.margin)
            cosine = torch.where(one_hot > 0, target_shifted, cosine)
        return cosine * self.scale


def build_classification_head(
    head: str,
    feature_dim: int,
    num_classes: int,
    aam_margin: float = 0.2,
    aam_scale: float = 30.0,
) -> nn.Module:
    '''Build a classification head compatible with :class:`AudioClassificationPipeline`.'''
    head_name = str(head or 'linear').lower()
    if head_name in ('linear', 'fc'):
        return nn.Linear(int(feature_dim), int(num_classes))
    if head_name in ('cosine', 'cos'):
        return AAMSoftmax(feature_dim, num_classes, margin=0.0, scale=aam_scale)
    if head_name in ('aam', 'aam_softmax', 'aam-softmax', 'arcface', 'arc_face'):
        return AAMSoftmax(feature_dim, num_classes, margin=aam_margin, scale=aam_scale)
    raise ValueError(f'unsupported classification head: {head!r}')


class ECAPATDNN(BasicModel):
    '''ECAPA-TDNN speaker embedding network.

    The input follows codon's audio convention ``[B, in_channels, T]`` and the
    output is an ``[B, embedding_dim]`` utterance embedding. The model is a
    single-channel TDNN followed by ``num_blocks`` SE-Res2Net blocks, multi-layer
    feature aggregation (MFA), attentive statistics pooling and a projection.

    Args:
        in_channels: Number of input feature channels (e.g. 80 log-mel bins).
        channels: Channel width per block, or a sequence of length
            ``num_blocks + 2`` (block widths including MFA output; SpeechBrain
            checkpoint convention ``[512, 512, 512, 512, 1536]``).
        embedding_dim: Output embedding dimension.
        num_blocks: Number of SE-Res2Net blocks.
        kernel_sizes: Length ``num_blocks + 2`` (initial TDNN, blocks, MFA).
        dilations: Length ``num_blocks + 2``.
        res2_scale: Number of Res2Net channel groups.
        se_channels: Target SE bottleneck channels (converted to a reduction ratio).
        attention_channels: Hidden channels of attentive statistics pooling.
        global_context: Whether pooling attention sees global mean/std context.
        groups: Groups per convolution stage (length ``num_blocks + 2``).
        dropout: Dropout in the TDNN / SE-Res2 blocks.
        mfa_channels: Output channels of the MFA layer.
        norm: Normalization type passed to :class:`ConvBlock`.
        activation: Activation passed to :class:`ConvBlock`.
        mask_padding: Zero padded frames using ``lengths`` between stages.
        normalize_embedding: L2-normalize the output embedding.
    '''

    __remote_resource__ = {
        'repo': 'speechbrain/spkrec-ecapa-voxceleb',
        'files': ['embedding_model.ckpt'],
        'repo_type': 'model',
    }

    def __init__(
        self,
        in_channels: int = 80,
        channels=512,
        embedding_dim: int = 192,
        num_blocks: int = 3,
        kernel_sizes: Optional[Sequence[int]] = None,
        dilations: Optional[Sequence[int]] = None,
        res2_scale: int = 8,
        se_channels: int = 128,
        attention_channels: int = 128,
        global_context: bool = True,
        groups: Optional[Sequence[int]] = None,
        dropout: float = 0.0,
        mfa_channels: Optional[int] = None,
        norm: str = 'batch',
        activation: str = 'relu',
        mask_padding: bool = True,
        normalize_embedding: bool = False,
    ):
        super().__init__()
        in_channels = int(in_channels)
        embedding_dim = int(embedding_dim)
        num_blocks = int(num_blocks)
        res2_scale = int(res2_scale)
        se_channels = int(se_channels)
        attention_channels = int(attention_channels)
        if in_channels <= 0:
            raise ValueError(f'in_channels must be positive, got {in_channels}')
        if embedding_dim <= 0:
            raise ValueError(f'embedding_dim must be positive, got {embedding_dim}')
        if num_blocks < 1:
            raise ValueError(f'num_blocks must be >= 1, got {num_blocks}')
        if res2_scale < 1:
            raise ValueError(f'res2_scale must be >= 1, got {res2_scale}')
        if se_channels <= 0:
            raise ValueError(f'se_channels must be positive, got {se_channels}')
        if attention_channels <= 0:
            raise ValueError(f'attention_channels must be positive, got {attention_channels}')
        if dropout < 0 or dropout >= 1:
            raise ValueError(f'dropout must be in [0, 1), got {dropout}')

        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.num_blocks = num_blocks
        self.res2_scale = res2_scale
        self.se_channels = se_channels
        self.attention_channels = attention_channels
        self.global_context = bool(global_context)
        self.dropout = float(dropout)
        self.mask_padding = bool(mask_padding)
        self.normalize_embedding = bool(normalize_embedding)

        block_channels, default_mfa_channels = _resolve_channels(channels, num_blocks)
        self.block_channels = block_channels
        self.mfa_channels = int(default_mfa_channels if mfa_channels is None else mfa_channels)
        if self.mfa_channels <= 0:
            raise ValueError(f'mfa_channels must be positive, got {self.mfa_channels}')

        if kernel_sizes is None:
            kernel_sizes = [5] + [3] * num_blocks + [1]
        if dilations is None:
            dilations = [1] + list(range(2, 2 + num_blocks)) + [1]
        if groups is None:
            groups = [1] * (num_blocks + 2)
        kernel_sizes = [int(k) for k in kernel_sizes]
        dilations = [int(d) for d in dilations]
        groups = [int(g) for g in groups]
        expected = num_blocks + 2
        if len(kernel_sizes) != expected or len(dilations) != expected or len(groups) != expected:
            raise ValueError(
                f'kernel_sizes, dilations and groups must have length {expected}, got '
                f'{len(kernel_sizes)}, {len(dilations)}, {len(groups)}'
            )
        if any(k <= 0 for k in kernel_sizes) or any(d <= 0 for d in dilations) or any(g <= 0 for g in groups):
            raise ValueError('kernel_sizes, dilations and groups must be positive')
        self.kernel_sizes = kernel_sizes
        self.dilations = dilations
        self.groups = groups
        self.norm = norm
        self.activation = activation

        def same_padding(kernel_size, dilation):
            return dilation * (kernel_size - 1) // 2

        self.blocks = nn.ModuleList()
        self.blocks.append(
            ConvBlock(
                in_channels, block_channels[0], kernel_size=kernel_sizes[0],
                padding=same_padding(kernel_sizes[0], dilations[0]),
                dilation=dilations[0], groups=groups[0], bias=True, dim=1,
                norm=norm, activation=activation, dropout=dropout, act_before_norm=True,
            )
        )
        for index in range(num_blocks):
            out_channels = block_channels[index + 1]
            se_reduction = max(1, out_channels // se_channels)
            self.blocks.append(
                SERes2Block(
                    block_channels[index], out_channels,
                    kernel_size=kernel_sizes[index + 1],
                    dilation=dilations[index + 1],
                    scale=res2_scale, se_reduction=se_reduction, dim=1,
                    norm=norm, activation=activation, dropout=dropout,
                )
            )

        mfa_in_channels = sum(block_channels[1:])
        self.mfa = ConvBlock(
            mfa_in_channels, self.mfa_channels, kernel_size=kernel_sizes[-1],
            padding=same_padding(kernel_sizes[-1], dilations[-1]),
            dilation=dilations[-1], groups=groups[-1], bias=True, dim=1,
            norm=norm, activation=activation, dropout=dropout, act_before_norm=True,
        )
        self.asp = AttentiveStatisticsPooling(
            self.mfa_channels, attention_channels=attention_channels,
            global_context=self.global_context,
        )
        self.asp_bn = nn.BatchNorm1d(self.mfa_channels * 2)
        self.fc = nn.Linear(self.mfa_channels * 2, embedding_dim)
        self.feature_dim = embedding_dim

    def _length_mask(self, lengths, batch_size: int, seq_len: int, device) -> torch.Tensor:
        if lengths is None:
            return torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        lengths = torch.as_tensor(lengths, device=device)
        if lengths.ndim != 1 or lengths.shape[0] != batch_size:
            raise ValueError(f'lengths must have shape [{batch_size}], got {tuple(lengths.shape)}')
        if torch.any(lengths < 1) or torch.any(lengths > seq_len):
            raise ValueError(f'lengths must be in [1, {seq_len}]')
        return torch.arange(seq_len, device=device).unsqueeze(0) < lengths.long().unsqueeze(1)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f'ECAPATDNN expects [B, C, T] input, got {x.ndim}D')
        if x.shape[1] != self.in_channels:
            raise ValueError(f'ECAPATDNN expects {self.in_channels} input channels, got {x.shape[1]}')
        if x.shape[-1] == 0:
            raise ValueError('input sequence length must be positive')
        batch_size, _, seq_len = x.shape
        mask = self._length_mask(lengths, batch_size, seq_len, x.device)

        def apply_mask(tensor):
            if not self.mask_padding or lengths is None:
                return tensor
            return tensor * mask.unsqueeze(1).to(dtype=tensor.dtype)

        x = apply_mask(self.blocks[0](x))
        features = []
        for block in self.blocks[1:]:
            x = block(x, lengths=lengths if lengths is not None else None)
            x = apply_mask(x)
            features.append(x)

        x = torch.cat(features, dim=1)
        x = apply_mask(self.mfa(x))
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)
        x = self.fc(x)
        if self.normalize_embedding:
            x = F.normalize(x, dim=-1)
        return x

    def _load_remote(self, local_paths: list, **kwargs):
        if not local_paths:
            raise ValueError('no local file downloaded')
        filename = self.__remote_resource__['files'][0]
        target = next((p for p in local_paths if os.path.basename(p) == filename), local_paths[0])
        state = torch.load(target, map_location='cpu', weights_only=True)
        state = remap_ecapa_keys(state)
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f'missing ECAPATDNN keys after remap: {missing[:8]}')
        if unexpected:
            # Checkpoints may carry classifier or auxiliary heads; ignore those.
            pass
        return self


ECAPA_TDNN = ECAPATDNN


class ECAPAClassifier(BasicModel):
    '''ECAPA-TDNN encoder with a linear/cosine/AAM softmax classification head.'''

    def __init__(
        self,
        encoder: nn.Module,
        num_classes: int,
        embedding_dim: Optional[int] = None,
        head: str = 'linear',
        dropout: float = 0.0,
        aam_margin: float = 0.2,
        aam_scale: float = 30.0,
        normalize_embedding: bool = False,
    ):
        super().__init__()
        num_classes = int(num_classes)
        if num_classes <= 0:
            raise ValueError(f'num_classes must be positive, got {num_classes}')
        if embedding_dim is None:
            embedding_dim = getattr(encoder, 'embedding_dim', getattr(encoder, 'feature_dim', None))
        embedding_dim = int(embedding_dim or 0)
        if embedding_dim <= 0:
            raise ValueError('embedding_dim could not be determined from the encoder')
        self.encoder = encoder
        self.embedding_dim = embedding_dim
        self.feature_dim = embedding_dim
        self.num_classes = num_classes
        self.dropout = nn.Dropout(float(dropout))
        self.normalize_embedding = bool(normalize_embedding)
        self.classifier_head = str(head or 'linear').lower()
        self.classifier = build_classification_head(
            self.classifier_head, embedding_dim, num_classes,
            aam_margin=aam_margin, aam_scale=aam_scale,
        )
        self.head = self.classifier
        self.needs_labels = isinstance(self.classifier, AAMSoftmax) and self.classifier.margin > 0

    def forward(self, mel: torch.Tensor, lengths: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        output = self.encoder(mel) if lengths is None else self.encoder(mel, lengths=lengths)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if isinstance(output, dict):
            for key in ('embedding', 'x_norm_clstoken', 'hidden_states', 'output'):
                if key in output:
                    output = output[key]
                    break
            else:
                output = next(iter(output.values()))
        embeddings = output
        if embeddings.ndim > 2:
            embeddings = embeddings.mean(dim=1)
        if self.normalize_embedding:
            embeddings = F.normalize(embeddings, dim=-1)
        embeddings = self.dropout(embeddings)
        if isinstance(self.classifier, AAMSoftmax):
            return self.classifier(embeddings, labels if self.needs_labels else None)
        return self.classifier(embeddings)


def remap_ecapa_keys(state_dict) -> Dict[str, torch.Tensor]:
    '''Remap SpeechBrain ECAPA-TDNN checkpoints to codon key names.'''
    if not isinstance(state_dict, dict):
        raise TypeError('state_dict must be a dict')
    state = dict(state_dict)
    for wrapper in ('embedding_model', 'model', 'state_dict'):
        candidate = state.get(wrapper)
        if isinstance(candidate, dict) and any(torch.is_tensor(v) for v in candidate.values()):
            state = candidate
            break

    mapped = {}
    for key, value in state.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        if key.startswith('embedding_model.'):
            key = key[len('embedding_model.'):]
        new_key = key
        squeeze_last = False
        match = re.match(
            r'^blocks\.(\d+)\.se_block\.conv([12])(?:\.conv)?\.(weight|bias)$', key
        )
        if match:
            index = int(match.group(1))
            fc_index = 0 if match.group(2) == '1' else 2
            suffix = match.group(3)
            new_key = f'blocks.{index}.se.fc.{fc_index}.{suffix}'
            squeeze_last = suffix == 'weight'
        elif key.startswith('fc.conv.'):
            suffix = key[len('fc.conv.'):]
            new_key = f'fc.{suffix}'
            squeeze_last = suffix == 'weight'
        elif key in ('fc.weight', 'fc.bias'):
            new_key = key
            squeeze_last = key == 'fc.weight'
        elif key.startswith('asp_bn.norm.'):
            new_key = 'asp_bn.' + key[len('asp_bn.norm.'):]
        else:
            new_key = key.replace('.conv.conv.', '.conv.').replace('.norm.norm.', '.norm.')
            new_key = new_key.replace('.res2net_block.blocks.', '.branches.')
        if squeeze_last and torch.is_tensor(value) and value.ndim > 2:
            value = value.reshape(value.shape[0], value.shape[1])
        mapped[new_key] = value
    return mapped
