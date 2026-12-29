from typing import List, Optional, Union
import torch
import torch.nn as nn
from codon.base import BasicModel

from codon.model.cache import ModelCache, build_cache
from codon.model.sampler import Sampler
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput
from codon.block.embedding import InterleavedRotaryEmbedding
from codon.ops import ValueResidualState

from .config import MotifChordConfig
from .vision import MotifChordVisionProjector
from .audio import MotifChordAudioProjector
from .vector import MotifChordVectorProjector
from .decoder import HybridDecoder
from .utils import make_layer_pattern


class MotifChord(CausalLanguageModel):
    '''
    GDN + Gated GQA hybrid backbone with a DINOv3 vision tower and a Whisper audio tower attached.

    ## Multimodal: the codon.j2 placeholder convention

    `codon/res/codon.j2` renders each modality as in-sequence placeholders:

        <|modality_image_start|><|modality_image_pad|>...<|modality_image_end|>
        <|modality_audio_start|><|modality_audio_pad|>...<|modality_audio_end|>
        <|action_start|><|action_pad|>...<|action_end|>            (per-frame video reuses the image form)
        <|proprio_start|><|proprio_pad|>...<|proprio_end|>
        <|tactile_start|><|tactile_pad|>...<|tactile_end|>

    `Session._expand_image_patches` / `_expand_audio_patches` / `_expand_vector_blocks`
    The inner pads expand into N placeholders based on image size, mel length and vector row count;
    `Session.to_tensors()` yields their absolute positions (`image_patch_indices` /
    `audio_patch_indices` / `action_patch_indices` / `proprio_patch_indices` /
    `tactile_patch_indices`). This model's forward only does **in-place writes**:

        x[b, image_patch_indices[b]] = vision features
        x[b, audio_patch_indices[b]] = audio features
        x[b, action_patch_indices[b]] = action features (MotifChordVectorProjector)

    Sequence length is unchanged, so text tokens keep the same RoPE positions as without modalities; during decode
    (`past_key_values` non-empty, no modalities passed) the positions written by prefill are reused.

    Difference from the old interface: it no longer accepts the `pixel_values` / `mel` prefix-concatenation arguments - that layout
    left the template's pad tokens running through `token_emb` and put modality features at the start of the sequence, misaligned
    with the codon.j2 placeholder semantics.

    ## Compatibility with ModelCache

    - Placeholders are **written in place** (sequence length unchanged), so `ModelCache.seq_length` is the true position:
      decode continues from `start_pos = cache.seq_length`; positions never drift because of modalities, and no
      "subtract the modality length" compensation is needed.
    - In the hybrid backbone GDN counts steps (`GatedDeltaAttentionLayerCache._seq_len`) while
      GQA uses the KV length (`KVLayerCache.k.shape[2]`); the two always agree after prefill / decode.
    - Modalities are injected during prefill only; a non-empty `past_key_values` means incremental prefill (new image / new audio),
      and `generate` continues from the cache length instead of resetting positions to 0.
    - Decode steps never re-pass modalities and never re-run the vision / audio towers: `forward(images=None, audios=None)`
      reuses the key/value written by prefill.
    '''

    supports_image = True
    supports_audio = True
    supports_thinking = True
    audio_subtypes = ('speech', 'music')

    def __init__(self, config: MotifChordConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.model_dim)
        self.dropout = nn.Dropout(config.dropout)

        self.position_emb = InterleavedRotaryEmbedding(
            model_dim=config.model_dim // config.num_heads,
            num_axes=1,
        )

        layer_pattern = make_layer_pattern(config.num_layers)
        self.decoder = nn.ModuleList([
            HybridDecoder(
                config=config,
                layer_type=layer_pattern[idx],
                rope_emb=self.position_emb,
                idx=idx,
            )
            for idx in range(config.num_layers)
        ])

        self.norm = nn.RMSNorm(config.model_dim)
        self.proj_out = nn.Linear(config.model_dim, config.vocab_size, bias=False)

        if config.tie_weights:
            self.proj_out.weight = self.token_emb.weight

        self.vision = MotifChordVisionProjector(config)
        self.audio = MotifChordAudioProjector(config)
        # Continuous-vector modalities: action / proprioception / tactile (no frozen encoder, pure projection towers)
        self.action_proj = MotifChordVectorProjector(config, config.action_dim)
        self.proprio_proj = MotifChordVectorProjector(config, config.proprio_dim)
        self.tactile_proj = MotifChordVectorProjector(config, config.tactile_dim)

    # ---- multimodal placeholder parameters (used by Session when expanding placeholders, see codon.utils.media.modal_config) ----
    @property
    def image_patch_size(self) -> int:
        return int(self.config.vision_patch_size)

    @property
    def audio_pool_stride(self) -> int:
        return int(self.config.audio_pool_stride)

    @property
    def audio_num_mel_bins(self) -> int:
        return int(self.config.audio_num_mel_bins)

    # ---- placeholder utilities (codon.j2 multimodal convention) ----

    @staticmethod
    def _scan_patch_indices(input_ids: torch.Tensor, patch_id: int) -> torch.Tensor:
        '''
        Scan input_ids for the absolute positions of placeholder tokens.

        Returns:
            torch.Tensor: [B, P] position matrix; rows with fewer placeholders are padded with -1
                (rows may hold different counts; -1 entries are filtered out before injection).
        '''
        rows = [
            (input_ids[b] == patch_id).nonzero(as_tuple=False).flatten()
            for b in range(input_ids.shape[0])
        ]
        width = max((row.numel() for row in rows), default=0)
        indices = input_ids.new_full((len(rows), width), -1)
        for b, row in enumerate(rows):
            indices[b, :row.numel()] = row
        return indices

    @staticmethod
    def _per_batch_items(items, batch_size: int) -> Optional[list]:
        '''
        Normalise modality inputs into one nested list per batch row.

        A single Tensor / flat list is broadcast to every row; a nested list is treated as
        per-row modalities. None or an empty list returns None (meaning no modality input).
        '''
        if items is None:
            return None
        if isinstance(items, torch.Tensor):
            items = [items]
        items = list(items)
        if not items:
            return None
        if isinstance(items[0], (list, tuple)):
            per_batch = [list(group) for group in items]
        else:
            per_batch = [list(items) for _ in range(batch_size)]

        if len(per_batch) != batch_size:
            raise ValueError(
                f'modality batch size {len(per_batch)} != input_ids batch size {batch_size}'
            )
        return per_batch

    def _inject_modality(
        self,
        x: torch.Tensor,
        projector: BasicModel,
        items,
        indices: Optional[torch.Tensor],
        name: str,
    ) -> torch.Tensor:
        '''
        Write the modality tower output into the placeholder positions: `x[b, indices[b]] = features`.

        Placeholder count and feature rows must match; no silent truncation (a mismatch raises,
        since silent truncation would leave unreplaced pad tokens that show up as mysterious CE loss in training).
        '''
        per_batch = self._per_batch_items(items, x.shape[0])
        if per_batch is None:
            if indices is not None and bool((indices >= 0).any()):
                raise ValueError(
                    f'{name}: the sequence has {name} placeholders, but no {name}s were provided'
                )
            return x
        if indices is None:
            raise ValueError(
                f'{name}: provide {name}s together with {name}_patch_indices (or {name}_patch_id)'
            )

        for b in range(x.shape[0]):
            idx = indices[b].to(device=x.device, dtype=torch.long)
            idx = idx[idx >= 0]
            group = per_batch[b]

            if idx.numel() == 0:
                if group:
                    raise ValueError(
                        f'{name}: batch {b} got {len(group)} inputs, but the sequence has no matching placeholders'
                    )
                continue

            feats = [projector(item.unsqueeze(0)).squeeze(0) for item in group]
            flat = torch.cat(feats, dim=0) if feats else x.new_zeros(0, x.shape[-1])

            if flat.shape[0] != idx.numel():
                raise ValueError(
                    f'{name}: batch {b} placeholder count {idx.numel()} != feature rows {flat.shape[0]}'
                )
            if int(idx.max()) >= x.shape[1]:
                raise ValueError(
                    f'{name}: batch {b} placeholder index out of range (max {int(idx.max())} >= seq_len {x.shape[1]})'
                )

            x[b, idx] = flat.to(x.dtype)

        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        images: Optional[List[torch.Tensor]] = None,
        image_patch_indices: Optional[torch.Tensor] = None,
        image_patch_id: Optional[int] = None,
        audios: Optional[List[torch.Tensor]] = None,
        audio_patch_indices: Optional[torch.Tensor] = None,
        audio_patch_id: Optional[int] = None,
        actions: Optional[List[torch.Tensor]] = None,
        action_patch_indices: Optional[torch.Tensor] = None,
        action_patch_id: Optional[int] = None,
        proprios: Optional[List[torch.Tensor]] = None,
        proprio_patch_indices: Optional[torch.Tensor] = None,
        proprio_patch_id: Optional[int] = None,
        tactiles: Optional[List[torch.Tensor]] = None,
        tactile_patch_indices: Optional[torch.Tensor] = None,
        tactile_patch_id: Optional[int] = None,
        mask: torch.Tensor = None,
        start_pos: Union[int, torch.Tensor] = 0,
        past_key_values: Optional[ModelCache] = None,
        output_attentions: bool = False,
        return_last_hidden: bool = False,
    ) -> CausalLanguageModelOutput:
        '''
        Args:
            input_ids: [B, L] token sequence rendered by Session + codon.j2 (including modality placeholders).
            images: list of image tensors, or one nested list per batch row. Needed during prefill only.
            image_patch_indices: [B, P] absolute image placeholder positions (`Session.to_tensors()` provides them).
            image_patch_id: image placeholder token id; when given, indices may be omitted and forward scans them itself.
            audios: list of mel spectrograms [num_mel_bins, T], shaped like images.
            audio_patch_indices: [B, P] absolute audio placeholder positions.
            audio_patch_id: audio placeholder token id, as above.
            actions: list of action chunks `[T, action_dim]` (or `[action_dim]`), shaped like images;
                the i-th chunk maps to the i-th `<|action_start|><|action_pad|><|action_end|>` triple in the sequence,
                occupying T pad positions.
            action_patch_indices / action_patch_id: action placeholder positions / token id, as above.
            proprios / proprio_patch_indices / proprio_patch_id: proprioception, same convention as action.
            tactiles / tactile_patch_indices / tactile_patch_id: tactile readings, same convention as action.
            mask: attention mask (0/1, 0 = padding). Note that GDN layers do not consume attention_mask;
                batched padding should use packed sequences instead.
            start_pos: starting position; with a cache it equals the cache's current sequence length.
            past_key_values: incremental decoding cache.
            output_attentions: whether to return per-layer attention weights.
            return_last_hidden: skip the LM-head projection and return the final
                normalised hidden states in ``last_hidden_state`` (``logits`` is None).
                Used by fused linear cross-entropy training.
        '''
        if image_patch_indices is None and image_patch_id is not None:
            image_patch_indices = self._scan_patch_indices(input_ids, image_patch_id)
        if audio_patch_indices is None and audio_patch_id is not None:
            audio_patch_indices = self._scan_patch_indices(input_ids, audio_patch_id)

        x = self.token_emb(input_ids)

        if images is not None or image_patch_indices is not None:
            x = self._inject_modality(x, self.vision, images, image_patch_indices, 'image')
        if audios is not None or audio_patch_indices is not None:
            x = self._inject_modality(x, self.audio, audios, audio_patch_indices, 'audio')

        for name, projector, items, indices, patch_id in (
            ('action', self.action_proj, actions, action_patch_indices, action_patch_id),
            ('proprio', self.proprio_proj, proprios, proprio_patch_indices, proprio_patch_id),
            ('tactile', self.tactile_proj, tactiles, tactile_patch_indices, tactile_patch_id),
        ):
            if indices is None and patch_id is not None:
                indices = self._scan_patch_indices(input_ids, patch_id)
            if items is not None or indices is not None:
                x = self._inject_modality(x, projector, items, indices, name)

        # modality features and token embeddings go through dropout together (dropout after injection, so modality features are not dropped)
        x = self.dropout(x)

        all_attentions = [] if output_attentions else None

        # Value Residual (ResFormer, arXiv:2410.17897): the cross-layer value carrier is recreated every forward.
        # The mixed value is written straight into the recurrent state / KV cache, so decoding each step only needs that step's V_1
        # and the cache contract is unchanged; incremental prefill chunks likewise take V_1 from their own first layer.
        value_residual_state = (
            None if getattr(self.config, 'value_residual', 'none') == 'none'
            else ValueResidualState()
        )

        for i, layer in enumerate(self.decoder):
            layer_past = None
            if isinstance(past_key_values, ModelCache):
                if past_key_values[i] is None:
                    past_key_values[i] = build_cache(layer.attn)
                layer_past = past_key_values[i]

            out = layer(
                hidden_states=x,
                attention_mask=mask,
                output_attentions=output_attentions,
                position_emb=self.position_emb,
                embedding_start=start_pos,
                past_key_value=layer_past,
                value_residual_state=value_residual_state,
            )
            x = out.output

            if output_attentions:
                all_attentions.append(out.attention_weights)

        x = self.norm(x)
        if return_last_hidden:
            return CausalLanguageModelOutput(
                logits=None,
                past_key_values=past_key_values,
                aux_loss=None,
                attentions=all_attentions,
                last_hidden_state=x,
            )
        logits = self.proj_out(x)

        return CausalLanguageModelOutput(
            logits=logits,
            past_key_values=past_key_values,
            aux_loss=None,
            attentions=all_attentions,
        )

    def generate(
        self,
        input_ids: torch.Tensor,
        images: Optional[List[torch.Tensor]] = None,
        image_patch_indices: Optional[torch.Tensor] = None,
        image_patch_id: Optional[int] = None,
        audios: Optional[List[torch.Tensor]] = None,
        audio_patch_indices: Optional[torch.Tensor] = None,
        audio_patch_id: Optional[int] = None,
        actions: Optional[List[torch.Tensor]] = None,
        action_patch_indices: Optional[torch.Tensor] = None,
        action_patch_id: Optional[int] = None,
        proprios: Optional[List[torch.Tensor]] = None,
        proprio_patch_indices: Optional[torch.Tensor] = None,
        proprio_patch_id: Optional[int] = None,
        tactiles: Optional[List[torch.Tensor]] = None,
        tactile_patch_indices: Optional[torch.Tensor] = None,
        tactile_patch_id: Optional[int] = None,
        mask: torch.Tensor = None,
        max_new_tokens: int = 100,
        sampler: Optional[Sampler] = None,
        temperature: float = 0.7,
        eos_token_id: Optional[int] = None,
        past_key_values: Optional[ModelCache] = None,
        constraint=None,
        use_decode_graph: bool = False,
    ) -> torch.Tensor:
        '''
        Multimodal autoregressive generation: modalities are injected during prefill only, decode is fed new tokens
        (`start_pos` comes from `past_key_values.seq_length`).

        sampler / temperature / eos_token_id / constraint behave exactly like
        `CausalLanguageModel.generate`.

        A non-empty `past_key_values` means "continue": prefill resumes from the cache's length,
        so multi-turn chats can incrementally prefill new images / audio (pass the corresponding new chunk as `mask`,
        or None directly - history tokens are always visible to the incremental segment).
        '''
        self.eval()
        if sampler is None:
            sampler = Sampler(temperature=temperature)
        if constraint is not None:
            sampler = sampler.with_constraint(constraint, eos_token_id=eos_token_id)
            if eos_token_id is None:
                eos_token_id = constraint.eos_token_id

        generated = input_ids.clone()

        if past_key_values is None:
            past_key_values = ModelCache().to(self.device)

        # continuation compatibility: when the caller passes a non-empty cache, resume from its length (multi-image / multi-turn incremental prefill);
        # an empty cache means 0, matching `CausalLanguageModel.generate`.
        prefill_start = past_key_values.seq_length

        # Pre-allocate the output buffer to avoid per-token `torch.cat` copying the whole history repeatedly (O(T^2) copy).
        prompt_len = generated.shape[1]
        capacity = prompt_len + max(1, int(max_new_tokens))
        buffer = generated.new_empty((generated.shape[0], capacity))
        buffer[:, :prompt_len] = generated
        filled = prompt_len

        with torch.no_grad():
            # 1. Prefill (modalities are injected here)
            outputs = self.forward(
                input_ids=input_ids,
                images=images,
                image_patch_indices=image_patch_indices,
                image_patch_id=image_patch_id,
                audios=audios,
                audio_patch_indices=audio_patch_indices,
                audio_patch_id=audio_patch_id,
                actions=actions,
                action_patch_indices=action_patch_indices,
                action_patch_id=action_patch_id,
                proprios=proprios,
                proprio_patch_indices=proprio_patch_indices,
                proprio_patch_id=proprio_patch_id,
                tactiles=tactiles,
                tactile_patch_indices=tactile_patch_indices,
                tactile_patch_id=tactile_patch_id,
                mask=mask,
                start_pos=prefill_start,
                past_key_values=past_key_values,
            )

            decode_graph = None
            if use_decode_graph and max_new_tokens > 1:
                if self.device.type == 'cuda' and torch.cuda.is_available():
                    from codon.exp.decode_graph import build_decode_graph_for_model
                    graph_capacity = past_key_values.seq_length + max(1, int(max_new_tokens))
                    decode_graph = build_decode_graph_for_model(
                        self, past_key_values, graph_capacity,
                        max_graphs=max_new_tokens - 1,
                    )
                if decode_graph is None:
                    import warnings
                    warnings.warn(
                        'use_decode_graph=True requested but DecodeGraph is unavailable '
                        '(CUDA is required and every layer cache must support static KV windows); '
                        'falling back to eager decode.',
                        RuntimeWarning, stacklevel=2,
                    )
            next_decode_pos = past_key_values.seq_length

            logits = outputs.logits[:, -1, :]
            next_token = sampler(logits)
            buffer[:, filled:filled + 1] = next_token
            filled += 1

            # 2. Decode (no more modalities, positions resume from the cache length)
            for _ in range(max_new_tokens - 1):
                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break

                if decode_graph is not None:
                    outputs = decode_graph.step(next_token, next_decode_pos)
                    next_decode_pos += 1
                else:
                    current_pos = past_key_values.seq_length
                    outputs = self.forward(
                        input_ids=next_token,
                        start_pos=current_pos,
                        past_key_values=past_key_values,
                    )

                logits = outputs.logits[:, -1, :]
                next_token = sampler(logits, input_ids=buffer[:, :filled])
                buffer[:, filled:filled + 1] = next_token
                filled += 1

            return buffer[:, :filled].clone()
