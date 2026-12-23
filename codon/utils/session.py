from codon.utils.tokens import PackedTokenizer
from codon.res import resolve_effort
from dataclasses import dataclass, field
from typing import Optional, Union, Literal, Sequence, Any
import copy
import torch
import json


MaskPolicy = Union[Literal['all', 'none', 'content', 'thought', 'answer', 'fim'], Sequence[bool]]

# A2 / codon.j2 vocabulary style (`<|...|>`). Session defaults to A1 bracket token names;
# if the vocabulary has `<|im_start|>`, everything switches to this mapping.
_ANGLE_TOKEN_NAMES = {
    'im_start': '<|im_start|>', 'im_end': '<|im_end|>',
    'system': '<|system|>', 'user': '<|user|>',
    'model': '<|model|>', 'tool': '<|tool_response|>',
    # Per-turn environment feedback (codon.j2: <|im_start|><|environment|>...<|im_end|>)
    'environment': '<|environment|>',
    'fim': '<|fim_middle|>',
    'cot_start': '<|thought_start|>', 'cot_end': '<|thought_end|>',
    # Thinking effort, placed right after cot_start
    'effort_low': '<|effort_low|>', 'effort_high': '<|effort_high|>', 'effort_max': '<|effort_max|>',
    # Tool calls (codon.j2: <|tool_call_start|>name<|tool_name_divider|>{...}<|tool_call_end|>)
    'tool_call_start': '<|tool_call_start|>', 'tool_call_end': '<|tool_call_end|>',
    'tool_name_divider': '<|tool_name_divider|>',
    'fim_pre': '<|fim_prefix|>', 'fim_mid': '<|fim_middle|>', 'fim_suf': '<|fim_suffix|>',
    'pad': '<|pad|>',
    'image_start': '<|modality_image_start|>', 'image_end': '<|modality_image_end|>',
    'image_patch': '<|modality_image_pad|>',
    'audio_start': '<|modality_audio_start|>', 'audio_end': '<|modality_audio_end|>',
    'audio_patch': '<|modality_audio_pad|>',
    'video_start': '<|modality_video_start|>', 'video_end': '<|modality_video_end|>',
    'video_patch': '<|modality_video_pad|>',
    # Video frames / timestamps (codon.j2: one image triple per frame)
    'frame_start': '<|frame_start|>', 'frame_end': '<|frame_end|>',
    'frame_sep': '<|frame_sep|>',
    'timestamp_start': '<|timestamp_start|>', 'timestamp_end': '<|timestamp_end|>',
    # Actions / proprioception / touch: continuous-value placeholders (start + pad + end triple; Session expands it)
    'action_start': '<|action_start|>', 'action_pad': '<|action_pad|>',
    'action_end': '<|action_end|>',
    'action_chunk_start': '<|action_chunk_start|>', 'action_sep': '<|action_sep|>',
    'action_chunk_end': '<|action_chunk_end|>',
    'action_terminate': '<|action_terminate|>', 'action_continue': '<|action_continue|>',
    'proprio_start': '<|proprio_start|>', 'proprio_pad': '<|proprio_pad|>',
    'proprio_end': '<|proprio_end|>',
    'tactile_start': '<|tactile_start|>', 'tactile_pad': '<|tactile_pad|>',
    'tactile_end': '<|tactile_end|>',
    # Observation / grounding: plain text blocks; the template only wraps the tokens
    'force_start': '<|force_start|>', 'force_end': '<|force_end|>',
    'camera_start': '<|camera_start|>', 'camera_end': '<|camera_end|>',
    'camera_id': '<|camera_id|>',
    'trajectory_start': '<|trajectory_start|>', 'trajectory_end': '<|trajectory_end|>',
    'waypoint_start': '<|waypoint_start|>', 'waypoint_end': '<|waypoint_end|>',
    'bbox_start': '<|bbox_start|>', 'bbox_end': '<|bbox_end|>',
    'point_start': '<|point_start|>', 'point_end': '<|point_end|>',
    'ref_start': '<|ref_start|>', 'ref_end': '<|ref_end|>',
    'grasp_start': '<|grasp_start|>', 'grasp_end': '<|grasp_end|>',
    # Remaining reserved tokens from codon/res LM['spec_token'] (parsed when present, otherwise None)
    'safe_escape': '<|safe_escape|>', 'unk': '<|unk|>', 'sep': '<|sep|>',
    'mask': '<|mask|>', 'bos': '<|bos|>', 'eos': '<|eos|>', 'endoftext': '<|endoftext|>',
}

#: Continuous-value placeholder modalities: logical name -> logical names of (start, end, pad).
#: Their codon.j2 form is uniformly `start + single pad + end`, expanded by Session according to the tensor's row count.
_PAD_BLOCK_MODALITIES = {
    'image': ('image_start', 'image_end', 'image_patch'),
    'audio': ('audio_start', 'audio_end', 'audio_patch'),
    'action': ('action_start', 'action_end', 'action_pad'),
    'proprio': ('proprio_start', 'proprio_end', 'proprio_pad'),
    'tactile': ('tactile_start', 'tactile_end', 'tactile_pad'),
}

#: Logical-name aliases: the new vocabulary's spelling (thought_end / tool_response ...) also resolves.
_TOKEN_ALIASES = {
    'thought_start': 'cot_start', 'thought_end': 'cot_end',
    'tool_response': 'tool', 'tool_call': 'tool_call_start',
    'modality_image_start': 'image_start', 'modality_image_end': 'image_end',
    'modality_image_pad': 'image_patch',
}

#: A1 vocabulary style (bracket token names).
_A1_TOKEN_NAMES = {
    'im_start': '[im_start]', 'im_end': '[im_end]',
    'system': '[system]', 'user': '[user]',
    'model': '[model]', 'tool': '[tool]',
    'fim': '[fim]',
    'cot_start': '[cot_start]', 'cot_end': '[cot_end]',
    # Thinking effort, placed right after cot_start
    'effort_low': '[effort_low]', 'effort_high': '[effort_high]', 'effort_max': '[effort_max]',
    # Tool calls (may be absent from the A1 vocabulary, then parsed as None)
    'tool_call_start': '[tool_call_start]', 'tool_call_end': '[tool_call_end]',
    'tool_name_divider': '[tool_name_divider]',
    'fim_pre': '[fim_pre]', 'fim_mid': '[fim_mid]', 'fim_suf': '[fim_suf]',
    'pad': '[pad]',
    'image_start': '[image_start]', 'image_end': '[image_end]',
    'image_patch': '[unused_43]',
    'audio_start': '[audio_start]', 'audio_end': '[audio_end]',
    'video_start': '[video_start]', 'video_end': '[video_end]',
}


def _match_token_key(table: dict, name: str) -> Optional[str]:
    '''Normalise every spelling to the logical name: 'im_end' / '[im_end]' / '<|im_end|>' / 'thought_end'.'''
    if not isinstance(name, str):
        return None
    if name in table:
        return name
    if name in _TOKEN_ALIASES:
        return _TOKEN_ALIASES[name]
    stripped = name.strip().strip('[]<>|').strip()
    if stripped in table:
        return stripped
    if stripped in _TOKEN_ALIASES:
        return _TOKEN_ALIASES[stripped]
    for key, text in table.items():
        if text == name:
            return key
    return None


def token_name_table(tokenizer: PackedTokenizer) -> dict:
    '''Return the `logical name -> token text` table for the vocabulary style (A2 / chord use `<|...|>`).'''
    if tokenizer.token_to_id(_ANGLE_TOKEN_NAMES['im_start']) is not None:
        return dict(_ANGLE_TOKEN_NAMES)
    return dict(_A1_TOKEN_NAMES)


def resolve_token_name(tokenizer: PackedTokenizer, name: str) -> Optional[str]:
    '''Logical name / A1 spelling / A2 spelling -> the actual token text (None when absent from the vocabulary).'''
    table = token_name_table(tokenizer)
    key = _match_token_key(table, name)
    if key is not None:
        return table[key]
    return name if tokenizer.token_to_id(name) is not None else None


def resolve_token_id(tokenizer: PackedTokenizer, name: str) -> Optional[int]:
    '''
    Logical name / A1 spelling / A2 spelling -> token id (None when absent from the vocabulary), without constructing a Session.

        resolve_token_id(tokenizer, '[im_end]')      # A1 vocabulary
        resolve_token_id(tokenizer, '<|im_end|>')    # A2 / chord vocabulary
        resolve_token_id(tokenizer, 'im_end')        # works for both
    '''
    resolved = resolve_token_name(tokenizer, name)
    return tokenizer.token_to_id(resolved) if resolved else None


@dataclass
class Message:
    ids: list[int]
    ignore_mask: list[bool] = field(default_factory=list)
    role: Optional[str] = None
    images: list[torch.Tensor] = field(default_factory=list)
    audios: list[torch.Tensor] = field(default_factory=list)     # mel spectrogram [num_mel_bins, frames]
    actions: list[torch.Tensor] = field(default_factory=list)    # action chunk [T, action_dim] / [action_dim]
    proprios: list[torch.Tensor] = field(default_factory=list)   # proprioception [T, proprio_dim]
    tactiles: list[torch.Tensor] = field(default_factory=list)   # touch readings [T, tactile_dim]

    def __post_init__(self):
        if not self.ignore_mask:
            self.ignore_mask = [False] * len(self.ids)
        if len(self.ignore_mask) != len(self.ids):
            raise ValueError(
                f'ignore_mask length {len(self.ignore_mask)} != ids length {len(self.ids)}'
            )

    def __len__(self) -> int:
        return len(self.ids)

    def _resolve_range(self, begin: int, end: int, include: tuple[bool, bool]) -> tuple[int, int]:
        lo = begin if include[0] else begin + 1
        hi = end + 1 if include[1] else end
        return max(0, lo), min(len(self.ids), hi)

    def mask_all(self) -> 'Message':
        self.ignore_mask = [True] * len(self.ids)
        return self

    def unmask_all(self) -> 'Message':
        self.ignore_mask = [False] * len(self.ids)
        return self

    def mask_before(self, index: int) -> 'Message':
        end = max(0, min(index, len(self.ids)))
        self.ignore_mask[:end] = [True] * end
        return self

    def mask_after(self, index: int) -> 'Message':
        start = max(0, index)
        self.ignore_mask[start:] = [True] * len(self.ignore_mask[start:])
        return self

    def mask_between(
        self, begin: int, end: int,
        include_boundaries: tuple[bool, bool] = (False, False)
    ) -> 'Message':
        lo, hi = self._resolve_range(begin, end, include_boundaries)
        self.ignore_mask[lo:hi] = [True] * (hi - lo)
        return self

    def unmask_between(
        self, begin: int, end: int,
        include_boundaries: tuple[bool, bool] = (False, False)
    ) -> 'Message':
        lo, hi = self._resolve_range(begin, end, include_boundaries)
        self.ignore_mask[lo:hi] = [False] * (hi - lo)
        return self

    def insert_before(self, index: int, data: list[int], ignore_mask: bool = True) -> 'Message':
        mask = [ignore_mask] * len(data) if isinstance(ignore_mask, bool) else list(ignore_mask)
        self.ids = self.ids[:index] + list(data) + self.ids[index:]
        self.ignore_mask = self.ignore_mask[:index] + mask + self.ignore_mask[index:]
        return self

    def insert_after(self, index: int, data: list[int], ignore_mask: bool = True) -> 'Message':
        return self.insert_before(index + 1, data, ignore_mask)

    def find(self, token_id: int, start: int = 0) -> int:
        try:
            return self.ids.index(token_id, start)
        except ValueError:
            return -1

    def find_last(self, token_id: int) -> int:
        for i in range(len(self.ids) - 1, -1, -1):
            if self.ids[i] == token_id:
                return i
        return -1


class Session:
    _ROLE_ALIAS = {
        'assistant': 'model',
        'instruction': 'system',
        'developer': 'system',
    }

    def __init__(
        self,
        tokenizer: PackedTokenizer,
        patch_size: int = 12,
        audio_pool_stride: int = 8,
        image_capab: Optional[bool] = None,
        audio_capab: Optional[bool] = None,
        video_capab: bool = False,
    ):
        '''
        Args:
            tokenizer: tokenizer already injected with the chat template (codon.j2 for A2 / chord vocabularies).
            patch_size: image patch size of the vision tower; decides how many placeholders
                <|modality_image_pad|> expands into (16 for DINOv3 ViT-B/16, 12 for MotifV1).
            audio_pool_stride: pooling stride applied after the audio tower's encoder output; decides
                how many placeholders <|modality_audio_pad|> expands into (Whisper Tiny + pool 8 -> 187).
            image_capab / audio_capab: modality capability switches for template rendering. None (default)
                means decided automatically from whether the current message carries that modality:
                render the placeholders when present, otherwise leave it untouched.
                codon.j2 defaults both variables to false, so they must be passed as true to render
                <|modality_image_start|>... instead of the "Your image modality is unsupported" text.
            video_capab: video capability switch, default False (models have no video tower).
        '''
        self.tokenizer = tokenizer
        self.patch_size = patch_size
        self.audio_pool_stride = max(1, int(audio_pool_stride))
        self.image_capab = image_capab
        self.audio_capab = audio_capab
        self.video_capab = video_capab
        self.messages: list[Message] = []

        self._tokens = dict(_A1_TOKEN_NAMES)
        self._ids: dict[str, Optional[int]] = {}
        self._maybe_use_angle_tokens()
        self._resolve_specials()

        self.policy: dict[str, MaskPolicy] = {
            'system': 'all',
            'user': 'all',
            'environment': 'all',        # environment feedback is not in the loss (codon.j2's <|environment|>)
            'tool': 'all',
            'model': 'content',
            'fim': 'fim',
        }

    def _maybe_use_angle_tokens(self) -> None:
        '''A2 vocabulary (`<|im_start|>` style) detection: switch token names and inject an empty template from codon.j2.'''
        if self.tokenizer.token_to_id('<|im_start|>') is None:
            return                       # A1 bracket style, keep the defaults
        self._tokens = dict(_ANGLE_TOKEN_NAMES)
        template = getattr(self.tokenizer, 'template', '')
        if not (template or '').strip():
            try:
                from codon.res import LM
                with open(LM['jinja'], encoding='utf-8') as f:
                    self.tokenizer.set_chat_template(f.read())
            except Exception:
                pass

    def _resolve_specials(self) -> None:
        self._ids = {k: self.tokenizer.token_to_id(v) for k, v in self._tokens.items()}

    # ---- Special token lookup (hides the two vocabulary styles) ----
    @property
    def tokens(self) -> dict:
        '''Logical name -> token text in the current vocabulary style.'''
        return dict(self._tokens)

    def _token_key(self, name: str) -> Optional[str]:
        '''Normalise every spelling to the logical name (see `_match_token_key`).'''
        return _match_token_key(self._tokens, name)

    def token_name(self, name: str) -> Optional[str]:
        '''Logical name / A1 spelling / A2 spelling -> token text in the current style (None when absent).'''
        key = self._token_key(name)
        return self._tokens.get(key) if key is not None else None

    def token_id(self, name: str) -> Optional[int]:
        '''
        Logical name / A1 spelling / A2 spelling -> token id (None when absent from the vocabulary).

        A1 vocabularies (`[im_end]`) and A2 / chord vocabularies (`<|im_end|>`) may be mixed;
        resolution follows the current vocabulary's actual style, e.g.:

            session.token_id('im_end')          # works for both styles
            session.token_id('[im_end]')        # A1 spelling
            session.token_id('<|im_end|>')      # A2 spelling
            session.token_id('thought_end')     # alias -> cot_end
        '''
        key = self._token_key(name)
        if key is not None:
            return self._ids.get(key)
        return self.tokenizer.token_to_id(name)     # the vocabulary happens to hold this exact token name

    def special_ids(self) -> set:
        '''Set of special token ids resolved in the current vocabulary style (used to filter structural tokens out of generated text).'''
        return {token_id for token_id in self._ids.values() if token_id is not None}

    def set_token(self, mapping: dict) -> 'Session':
        self._tokens.update(mapping)
        self._resolve_specials()
        return self

    def set_policy(self, role: str, policy: MaskPolicy) -> 'Session':
        self.policy[self._ROLE_ALIAS.get(role, role)] = policy
        return self

    def _encode_message(self, message: dict) -> list[int]:
        # Shallow-copy only the message dict so the defaults below never leak
        # into the caller's object; nested multimodal payloads are left
        # untouched (copy.deepcopy would clone every image/audio tensor).
        msg = dict(message)
        role = self._ROLE_ALIAS.get(msg.get('role', 'user'), msg.get('role', 'user'))
        msg['role'] = role
        if role == 'model':
            msg.setdefault('thought', None)
            msg.setdefault('reasoning_content', None)

        # codon.j2's modality capability switches default to false: without an explicit true only the
        # "Your image/audio modality is unsupported" text renders and the placeholders never appear.
        # Per-frame video (video + frames) reuses the vision tower, so it counts as has_image too.
        content = msg.get('content')
        items = content if isinstance(content, list) else []

        def _is_type(it, *names):
            return isinstance(it, dict) and str(it.get('type', '')).lower() in names

        has_image = any(
            _is_type(it, 'image') or (_is_type(it, 'video') and it.get('frames'))
            for it in items
        )
        has_audio = any(_is_type(it, 'audio') for it in items)

        return self.tokenizer.apply_chat_template(
            [msg],
            add_generation_prompt=False,
            tokenize=True,
            image_capab=has_image if self.image_capab is None else bool(self.image_capab),
            audio_capab=has_audio if self.audio_capab is None else bool(self.audio_capab),
            video_capab=bool(self.video_capab),
        )

    def _apply_policy(self, msg: Message, policy: MaskPolicy) -> None:
        if isinstance(policy, (list, tuple)):
            if len(policy) != len(msg):
                raise ValueError(f'explicit mask length {len(policy)} != message length {len(msg)}')
            msg.ignore_mask = [bool(x) for x in policy]
            return

        if policy == 'all':
            msg.mask_all()
        elif policy == 'none':
            msg.unmask_all()
        elif policy == 'content':
            # Only the model reply contributes to the loss: from thought_start (when thinking) or after
            # the role tag, unmask through the end of the message (inclusive of im_end), excluding the role tag itself.
            msg.mask_all()
            anchor = self._ids.get('cot_start')
            idx = msg.find(anchor) if anchor is not None else -1
            if idx < 0:
                role_id = self._ids.get(msg.role or '')
                idx = msg.find(role_id) if role_id is not None else -1
                if idx >= 0:
                    idx += 1             # skip the role tag; start at the reply body
            if idx >= 0:
                msg.unmask_between(idx, len(msg), include_boundaries=(True, True))
        elif policy == 'thought':
            msg.mask_all()
            s_id, e_id = self._ids.get('cot_start'), self._ids.get('cot_end')
            if s_id is None or e_id is None:
                return
            s = msg.find(s_id)
            e = msg.find(e_id, max(s, 0))
            if s >= 0 and e > s:
                msg.unmask_between(s, e, include_boundaries=(False, False))
        elif policy == 'answer':
            msg.mask_all()
            cot_end_id = self._ids.get('cot_end')
            im_end_id = self._ids.get('im_end')
            
            cot_end_idx = msg.find(cot_end_id) if cot_end_id is not None else -1
            im_end_idx = msg.find_last(im_end_id) if im_end_id is not None else -1
            if im_end_idx >= 0:
                model_id = self._ids.get('model')
                fallback_idx = msg.find(model_id) if model_id is not None else 0
                start_idx = cot_end_idx if cot_end_idx >= 0 else fallback_idx
                if start_idx >= 0 and im_end_idx > start_idx:
                    msg.unmask_between(start_idx, im_end_idx, include_boundaries=(False, True))
        elif policy == 'fim':
            msg.mask_all()
            mid_id = self._ids.get('fim_mid')
            end_id = self._ids.get('im_end')
            if mid_id is None or end_id is None:
                return
            mid_idx = msg.find(mid_id)
            end_idx = msg.find_last(end_id)
            if mid_idx >= 0 and end_idx > mid_idx:
                msg.unmask_between(mid_idx, end_idx, include_boundaries=(True, True))
        else:
            raise ValueError(f'unknown mask policy: {policy!r}')

    def _image_patch_count(self, img: torch.Tensor) -> int:
        '''Image -> patch token count of the vision tower ((h // patch_size) * (w // patch_size)).'''
        h, w = img.shape[-2], img.shape[-1]
        return (h // self.patch_size) * (w // self.patch_size)

    def _expand_image_patches(self, msg: Message) -> None:
        '''
        Scan the token sequence and fill the dynamically computed number of [image_patch] entries between [image_start] / [image_end],
        making sure the inserted patches carry ignore_mask True (no language-model loss on image features).

        Two template shapes are supported:
            <|modality_image_start|><|modality_image_end|>                       (insert into the gap)
            <|modality_image_start|><|modality_image_pad|><|modality_image_end|> (codon.j2, expand the single pad)
        '''
        start_id = self._ids.get('image_start')
        end_id = self._ids.get('image_end')
        patch_id = self._ids.get('image_patch') or self._ids.get('pad')

        if start_id is None or end_id is None or patch_id is None:
            return

        new_ids = []
        new_mask = []
        img_idx = 0

        i = 0
        n = len(msg.ids)
        while i < n:
            # codon.j2: start + single pad + end -> expand the pad into N
            if (msg.ids[i] == start_id and i + 2 < n
                    and msg.ids[i + 1] == patch_id and msg.ids[i + 2] == end_id):
                new_ids.append(start_id)
                new_mask.append(msg.ignore_mask[i])

                num_patches = 1
                if img_idx < len(msg.images):
                    num_patches = self._image_patch_count(msg.images[img_idx])
                    img_idx += 1

                new_ids.extend([patch_id] * num_patches)
                new_mask.extend([True] * num_patches)

                new_ids.append(end_id)
                new_mask.append(msg.ignore_mask[i + 2])
                i += 3
            # old template: start directly followed by end -> insert N in between
            elif msg.ids[i] == start_id and i + 1 < n and msg.ids[i+1] == end_id:
                new_ids.append(start_id)
                new_mask.append(msg.ignore_mask[i])

                if img_idx < len(msg.images):
                    num_patches = self._image_patch_count(msg.images[img_idx])

                    new_ids.extend([patch_id] * num_patches)
                    new_mask.extend([True] * num_patches)
                    img_idx += 1

                new_ids.append(end_id)
                new_mask.append(msg.ignore_mask[i+1])
                i += 2
            else:
                new_ids.append(msg.ids[i])
                new_mask.append(msg.ignore_mask[i])
                i += 1

        msg.ids = new_ids
        msg.ignore_mask = new_mask

    def _audio_token_count(self, mel: torch.Tensor) -> int:
        '''
        mel [num_mel_bins, frames] -> token count of the audio tower output.

        Matches `WhisperTinyAudioEncoder`'s downsampling chain: conv2 (kernel=3, stride=2, padding=1)
        compresses T frames to (T-1)//2 + 1, then a non-overlapping mean pool of stride `audio_pool_stride`
        (stride=8: 30s / 3000 frames -> 1500 -> 187).
        '''
        frames = mel.shape[-1]
        encoder_len = (frames - 1) // 2 + 1
        return max(1, encoder_len // self.audio_pool_stride)

    def _expand_audio_patches(self, msg: Message) -> None:
        '''
        Expand the single <|modality_audio_pad|> rendered by the template into N placeholders, symmetric
        to `_expand_image_patches` (N is decided by the mel length and `audio_pool_stride`).

        codon.j2's audio form is the triple <|modality_audio_start|><|modality_audio_pad|><|modality_audio_end|>;
        the expanded placeholders get ignore_mask True so no language-model loss is taken on audio features.
        '''
        start_id = self._ids.get('audio_start')
        end_id = self._ids.get('audio_end')
        patch_id = self._ids.get('audio_patch')

        if start_id is None or end_id is None or patch_id is None:
            return                       # the A1 vocabulary has no audio_patch token, so no expansion

        new_ids = []
        new_mask = []
        aud_idx = 0

        i = 0
        n = len(msg.ids)
        while i < n:
            if (msg.ids[i] == start_id and i + 2 < n
                    and msg.ids[i + 1] == patch_id and msg.ids[i + 2] == end_id):
                new_ids.append(start_id)
                new_mask.append(msg.ignore_mask[i])

                count = 1
                if aud_idx < len(msg.audios):
                    count = self._audio_token_count(msg.audios[aud_idx])
                    aud_idx += 1

                new_ids.extend([patch_id] * count)
                new_mask.extend([True] * count)

                new_ids.append(end_id)
                new_mask.append(msg.ignore_mask[i + 2])
                i += 3
            else:
                new_ids.append(msg.ids[i])
                new_mask.append(msg.ignore_mask[i])
                i += 1

        msg.ids = new_ids
        msg.ignore_mask = new_mask

    @staticmethod
    def _vector_rows(value: Any) -> int:
        '''
        continuous tensor -> placeholder row count (`[D]` / scalar counts as 1 row, `[T, D]` takes T).

        Analogous to images counting patches by (H//patch)*(W//patch) and audio counting mel frames:
        the placeholder count must equal the number of rows the projection tower outputs.
        '''
        if not isinstance(value, torch.Tensor):
            return 1
        if value.dim() < 2:
            return 1
        return max(1, int(value.shape[0]))

    def _expand_pad_blocks(
        self,
        msg: Message,
        start_id: Optional[int],
        end_id: Optional[int],
        patch_id: Optional[int],
        counts: Sequence[int],
    ) -> int:
        '''
        Expand each `start + single pad + end` triple into counts[i] pads (the i-th triple matches the i-th input).

        Unlike `_expand_image_patches`, only the triple form is recognised (codon.j2 renders triples for continuous modalities),
        and the caller computes each triple's pad count from the tensor shape. Expanded pads get ignore_mask True
        - they are "slots to be written with features", not targets to predict.

        Returns:
            int: how many counts were actually consumed (extra triples beyond counts get a single pad).
        '''
        if start_id is None or end_id is None or patch_id is None:
            return 0

        new_ids: list[int] = []
        new_mask: list[bool] = []
        used = 0
        i, n = 0, len(msg.ids)
        while i < n:
            if (msg.ids[i] == start_id and i + 2 < n
                    and msg.ids[i + 1] == patch_id and msg.ids[i + 2] == end_id):
                count = max(0, int(counts[used])) if used < len(counts) else 1
                used += 1
                new_ids.append(start_id)
                new_mask.append(msg.ignore_mask[i])
                new_ids.extend([patch_id] * count)
                new_mask.extend([True] * count)
                new_ids.append(end_id)
                new_mask.append(msg.ignore_mask[i + 2])
                i += 3
            else:
                new_ids.append(msg.ids[i])
                new_mask.append(msg.ignore_mask[i])
                i += 1

        msg.ids = new_ids
        msg.ignore_mask = new_mask
        return used

    def _expand_vector_blocks(self, msg: Message, name: str, blocks: Sequence[Any]) -> None:
        '''Expand the triple per `_PAD_BLOCK_MODALITIES[name]` (action / proprio / tactile go through here).'''
        start_key, end_key, patch_key = _PAD_BLOCK_MODALITIES[name]
        counts = [self._vector_rows(item) for item in blocks]
        used = self._expand_pad_blocks(
            msg,
            self._ids.get(start_key),
            self._ids.get(end_key),
            self._ids.get(patch_key),
            counts,
        )
        if used != len(counts):
            raise ValueError(
                f'{name}: template rendered {used} placeholder blocks but {len(counts)} inputs were given'
            )

    def _pop_gen_prompt(self) -> Optional[Message]:
        if self.messages and self.messages[-1].role == '__gen_prompt__':
            return self.messages.pop()
        return None
    
    def _append(self, msg: Message) -> None:
        gen = self._pop_gen_prompt()
        self.messages.append(msg)
        if gen is not None:
            self.messages.append(gen)

    @staticmethod
    def _action_steps(item: dict) -> list:
        '''
        Normalise `action_chunk` steps in codon.j2: list / tuple count as several steps,
        everything else (tensors / numpy arrays, i.e. array-like) counts as one block.

        Must stay character-for-character identical to the `raw_steps` branch of `codon.j2`, or the rendered triples and tensors stop matching.
        '''
        raw = item['actions'] if 'actions' in item else item.get('action')
        if raw is None:
            return []
        if isinstance(raw, (list, tuple)):
            return list(raw)
        return [raw]

    @staticmethod
    def _frame_image(frame: Any) -> Optional[torch.Tensor]:
        '''Per-frame video payloads -> image tensors (a frame is either the tensor itself or a mapping with image / image_url).'''
        if isinstance(frame, torch.Tensor):
            return frame
        if isinstance(frame, dict):
            for key in ('image', 'image_url', 'pixel_values'):
                value = frame.get(key)
                if isinstance(value, torch.Tensor):
                    return value
                if isinstance(value, dict) and isinstance(value.get('url'), torch.Tensor):
                    return value['url']
        return None

    def add_message(
        self, message: dict,
        mask: Optional[MaskPolicy] = None,
    ) -> 'Session':
        if 'tool_calls' in message.keys() and isinstance(message['tool_calls'], str):
            message['tool_calls'] = json.loads(message['tool_calls'])
        role = self._ROLE_ALIAS.get(message.get('role', 'user'), message.get('role', 'user'))

        images = []
        audios = []
        actions = []
        proprios = []
        tactiles = []
        content = message.get('content')
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get('type', '')).lower()
                if item_type == 'image':
                    if isinstance(item.get('image'), torch.Tensor):
                        images.append(item['image'])
                elif item_type == 'audio':
                    # mel spectrogram: either the 'audio' or the 'mel' key is accepted
                    audio = item.get('audio', item.get('mel'))
                    if isinstance(audio, torch.Tensor):
                        audios.append(audio)
                elif item_type == 'video':
                    # per-frame video: frames enter images in template order, reusing the same image placeholder expansion
                    for frame in item.get('frames') or []:
                        frame_image = self._frame_image(frame)
                        if frame_image is not None:
                            images.append(frame_image)
                elif item_type == 'action':
                    value = item.get('action')
                    if isinstance(value, torch.Tensor):
                        actions.append(value)
                elif item_type in ('action_chunk', 'actions', 'chunk'):
                    for step in self._action_steps(item):
                        if isinstance(step, torch.Tensor):
                            actions.append(step)
                elif item_type == 'proprio':
                    value = item.get('proprio', item.get('proprioception'))
                    if isinstance(value, torch.Tensor):
                        proprios.append(value)
                elif item_type in ('tactile', 'touch'):
                    value = item.get('tactile', item.get('touch'))
                    if isinstance(value, torch.Tensor):
                        tactiles.append(value)

        ids = self._encode_message(message)
        msg = Message(
            ids=ids, role=role,
            images=images, audios=audios,
            actions=actions, proprios=proprios, tactiles=tactiles,
        )
        self._apply_policy(msg, mask if mask is not None else self.policy.get(role, 'all'))

        if images: self._expand_image_patches(msg)
        if audios: self._expand_audio_patches(msg)
        if actions: self._expand_vector_blocks(msg, 'action', actions)
        if proprios: self._expand_vector_blocks(msg, 'proprio', proprios)
        if tactiles: self._expand_vector_blocks(msg, 'tactile', tactiles)

        self._append(msg)
        return self

    def add_messages(self, messages: list[dict]) -> 'Session':
        for m in messages:
            self.add_message(m)
        return self

    def _effort_key(self, effort: Optional[str] = None) -> str:
        '''Tier name -> token key ('xhigh' -> 'effort_high'); invalid tiers raise.'''
        return f'effort_{resolve_effort(effort)}'

    def add_generation_prompt(
        self,
        enable_thinking: bool = False,
        disable_thinking: bool = False,
        effort: Optional[str] = None,
    ) -> 'Session':
        '''
        Append the generation prompt <|im_start|><|model|>.

        Args:
            enable_thinking: open the thinking segment; the effort token follows <|thought_start|>.
            disable_thinking: emit an empty thinking segment <|thought_start|><|thought_end|> with no effort token.
            effort: thinking effort, 'minimal' / 'low' / 'medium' / 'high' / 'xhigh' / 'max' / 'ultra',
                collapsing into three tokens: minimal|low -> <|effort_low|>, medium|high|xhigh -> <|effort_high|>,
                max|ultra -> <|effort_max|>; None means the default tier EFFORT_DEFAULT.
                If the vocabulary lacks the token: an explicit tier raises, the default tier is silently omitted (old vocabularies).
        '''
        if enable_thinking and disable_thinking:
            raise ValueError('enable_thinking and disable_thinking cannot both be True')
        self._pop_gen_prompt()
        parts = ['im_start', 'model']
        if enable_thinking:
            parts.append('cot_start')
            effort_key = self._effort_key(effort)
            if self._ids.get(effort_key) is not None:
                parts.append(effort_key)
            elif effort is not None:
                raise ValueError(
                    f'effort token {self._tokens.get(effort_key, effort_key)!r} not found in vocab'
                )
        elif disable_thinking:
            parts.extend(['cot_start', 'cot_end'])
        ids: list[int] = []
        for key in parts:
            tid = self._ids.get(key)
            if tid is None:
                raise ValueError(f'token {self._tokens.get(key, key)!r} not found in vocab')
            ids.append(tid)
        msg = Message(ids=ids, role='__gen_prompt__')
        msg.mask_all()
        self.messages.append(msg)
        return self

    def pop(self, index: int = -1) -> Message:
        return self.messages.pop(index)

    def clear(self) -> 'Session':
        self.messages.clear()
        return self

    def pad_to(
        self,
        length: int,
        side: Literal['left', 'right'] = 'right',
    ) -> 'Session':
        current_len = len(self)
        if current_len >= length:
            return self
        pad_id = self._ids.get('pad')
        if pad_id is None:
            raise ValueError('pad token not found in tokenizer')
        delta = length - current_len
        pad_msg = Message(
            ids=[pad_id] * delta,
            ignore_mask=[True] * delta,
            role='__padding__',
        )
        if side == 'right':
            self.messages.append(pad_msg)
        elif side == 'left':
            self.messages.insert(0, pad_msg)
        else:
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        return self

    @property
    def input_ids(self) -> list[int]:
        out: list[int] = []
        for m in self.messages:
            out.extend(m.ids)
        return out

    @property
    def ignore_mask(self) -> list[bool]:
        out: list[bool] = []
        for m in self.messages:
            out.extend(m.ignore_mask)
        return out

    @property
    def labels(self) -> list[int]:
        return [-100 if ig else tid for tid, ig in zip(self.input_ids, self.ignore_mask)]

    def to_tensors(
        self,
        device: Union[str, torch.device] = 'cpu',
        pad_to: Optional[int] = None,
        batch_dim: bool = False,
    ) -> dict[str, torch.Tensor]:
        ids_list: list[int] = []
        mask_list: list[bool] = []
        for m in self.messages:
            ids_list.extend(m.ids)
            mask_list.extend(bool(x) for x in m.ignore_mask)
        n_real = len(ids_list)
        if pad_to is not None and n_real < pad_to:
            pad_id_token = self._ids.get('pad') or 0
            delta = pad_to - n_real
            ids_list.extend([pad_id_token] * delta)
            mask_list.extend([True] * delta)

        # Vectorized: one tensor construction and one mask assignment instead
        # of Python list comprehensions over every token plus five separate
        # enumerate scans (the hot path of SFT data collation).
        input_ids = torch.tensor(ids_list, dtype=torch.long, device=device)
        labels = input_ids.clone()
        labels[torch.tensor(mask_list, dtype=torch.bool, device=device)] = -100
        attn_len = len(ids_list)
        if pad_to is not None and n_real < attn_len:
            attention_mask = torch.zeros(attn_len, dtype=torch.long, device=device)
            attention_mask[:n_real] = 1
        else:
            attention_mask = torch.ones(attn_len, dtype=torch.long, device=device)

        def index_tensor(token_id: Optional[int]) -> torch.Tensor:
            if token_id is None:
                return torch.empty(0, dtype=torch.long, device=device)
            return torch.nonzero(input_ids == token_id, as_tuple=False).flatten()

        out = {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
            'image_patch_indices': index_tensor(self._ids.get('image_patch')),
            'audio_patch_indices': index_tensor(self._ids.get('audio_patch')),
            'action_patch_indices': index_tensor(self._ids.get('action_pad')),
            'proprio_patch_indices': index_tensor(self._ids.get('proprio_pad')),
            'tactile_patch_indices': index_tensor(self._ids.get('tactile_pad')),
        }

        all_images = []
        all_audios = []
        all_actions = []
        all_proprios = []
        all_tactiles = []
        for m in self.messages:
            all_images.extend(m.images)
            all_audios.extend(m.audios)
            all_actions.extend(m.actions)
            all_proprios.extend(m.proprios)
            all_tactiles.extend(m.tactiles)
        
        out['images'] = [img.to(device) for img in all_images]
        out['audios'] = [mel.to(device) for mel in all_audios]
        out['actions'] = [item.to(device) for item in all_actions]
        out['proprios'] = [item.to(device) for item in all_proprios]
        out['tactiles'] = [item.to(device) for item in all_tactiles]

        if batch_dim:
            out['input_ids'] = out['input_ids'].unsqueeze(0)
            out['labels'] = out['labels'].unsqueeze(0)
            out['attention_mask'] = out['attention_mask'].unsqueeze(0)
            out['image_patch_indices'] = out['image_patch_indices'].unsqueeze(0)
            out['audio_patch_indices'] = out['audio_patch_indices'].unsqueeze(0)
            out['action_patch_indices'] = out['action_patch_indices'].unsqueeze(0)
            out['proprio_patch_indices'] = out['proprio_patch_indices'].unsqueeze(0)
            out['tactile_patch_indices'] = out['tactile_patch_indices'].unsqueeze(0)

        return out

    def decode(self, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(self.input_ids, skip_special_tokens=skip_special_tokens)

    def __len__(self) -> int:
        return sum(len(m) for m in self.messages)

    def __iter__(self):
        return iter(self.messages)

    def __getitem__(self, idx: int) -> Message:
        return self.messages[idx]
