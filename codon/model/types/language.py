from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, TYPE_CHECKING, Tuple, Union
import torch
import torch.nn.functional as F
from codon.base import BasicModel
from codon.model.cache import ModelCache
from codon.model.sampler import Sampler

import inspect

if TYPE_CHECKING:
    from codon.model.grammar import JSONConstraint


#: Allowed audio sub-types for a model declaring audio capability (canonical values):
#:   'speech'  -> speech (human voice / spoken language)
#:   'music'   -> music
#:   'general' -> general (ignores content, covers both above)
AUDIO_SUBTYPES: Tuple[str, ...] = ('speech', 'music', 'general')

#: sub-type alias -> canonical value; configs may also write the Chinese aliases directly.
_AUDIO_SUBTYPE_ALIASES: Dict[str, str] = {
    'speech': 'speech', 'voice': 'speech', '说话声': 'speech', '语音': 'speech',
    'music': 'music', '音乐': 'music',
    'general': 'general', 'generic': 'general', '通用': 'general',
}


def normalize_audio_subtypes(subtypes: Union[str, Iterable[str], None]) -> Tuple[str, ...]:
    '''Normalise a declared audio sub-type into a deduplicated tuple ordered like AUDIO_SUBTYPES.

    Accepts a single string (`'speech'`) or any iterable of strings (`['music', 'speech']`),
    while `None` / an empty set returns `()`. A declaration containing 'general' collapses to
    `('general',)` because it already covers the remaining sub-types. Unknown sub-types raise ValueError.
    '''
    if subtypes is None:
        return ()
    if isinstance(subtypes, str):
        subtypes = (subtypes,)
    if not isinstance(subtypes, Iterable):
        raise TypeError(
            f'audio_subtypes must be a str or an iterable of str, '
            f'got {type(subtypes).__name__}'
        )

    resolved: List[str] = []
    for subtype in subtypes:
        if not isinstance(subtype, str):
            raise TypeError(
                f'audio subtype must be a str, got {type(subtype).__name__}'
            )
        key = subtype.strip().lower()
        if key not in _AUDIO_SUBTYPE_ALIASES:
            raise ValueError(
                f'unknown audio subtype {subtype!r}; '
                f'expected one of {AUDIO_SUBTYPES} (aliases: speech/说话声/语音, '
                f'music/音乐, general/通用)'
            )
        canonical = _AUDIO_SUBTYPE_ALIASES[key]
        if canonical not in resolved:
            resolved.append(canonical)

    if 'general' in resolved:
        return ('general',)
    return tuple(name for name in AUDIO_SUBTYPES if name in resolved)


@dataclass
class CausalLanguageModelOutput:
    '''
    Output of causal language model.

    Attributes:
        logits (torch.Tensor): Prediction logits.
        past_key_values (ModelCache, optional): The updated ModelCache container.
        aux_loss (torch.Tensor, optional): Auxiliary loss.
        attentions (list, optional): List of attention weights.
        hidden_states (tuple, optional): Tuple of hidden states.
        last_hidden_state (torch.Tensor, optional): Final normalised hidden states
            before the LM projection, returned when forward is called with
            ``return_last_hidden=True`` (used by fused linear cross-entropy).
    '''
    logits: Optional[torch.Tensor]
    past_key_values: Optional[ModelCache] = None
    aux_loss: Optional[torch.Tensor] = None
    attentions: Optional[List[torch.Tensor]] = None
    hidden_states: Optional[Tuple[torch.Tensor]] = None
    last_hidden_state: Optional[torch.Tensor] = None


@dataclass
class ModelMeta:
    '''
    Capability metadata for the model, declaring what this CausalLanguageModel supports.

    Everything defaults to False: a subclass that declares nothing is treated as a plain-text base model
    (no thinking, no tools, no audio), and downstream layers (service, chat pipeline, eval) read these flags instead of guessing.

    Attributes:
        supports_image (bool): whether image input is supported (multimodal).
        supports_thinking (bool): whether thinking (CoT / reasoning segments) is supported.
        supports_tool (bool): whether tool calling (function calling) is supported.
        supports_audio (bool): whether audio input is supported (multimodal).
        audio_subtypes (Tuple[str, ...]): audio sub-types, see `AUDIO_SUBTYPES`:
            'speech' / 'music' / 'general'. Empty (`()`) when audio is off;
            Audio enabled without explicit sub-types is treated as ('general',); 'general' covers the other sub-types.
    '''
    supports_image: bool = False
    supports_thinking: bool = False
    supports_tool: bool = False
    supports_audio: bool = False
    audio_subtypes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.audio_subtypes = normalize_audio_subtypes(self.audio_subtypes)
        if not self.supports_audio:
            # "no audio support" wins: when supports_audio is off the sub-types are cleared,
            # so meta never contradicts itself and a subclass can disable audio with supports_audio = False alone.
            self.audio_subtypes = ()
        elif not self.audio_subtypes:
            # Declaring only supports_audio = True is treated as "general".
            self.audio_subtypes = ('general',)

    def to_dict(self) -> Dict[str, Any]:
        '''Expand to a plain dict, handy for writing API responses.'''
        return {
            'supports_image': self.supports_image,
            'supports_thinking': self.supports_thinking,
            'supports_tool': self.supports_tool,
            'supports_audio': self.supports_audio,
            'audio_subtypes': list(self.audio_subtypes),
        }

    def supports_audio_subtype(self, subtype: str) -> bool:
        '''Whether the given audio sub-type is supported: 'speech' / 'music' / 'general' (Chinese aliases accepted too).

        Declaring 'general' counts as covering 'speech' / 'music'.
        '''
        if not self.supports_audio:
            return False
        resolved = normalize_audio_subtypes(subtype)
        if not resolved:
            return False
        return 'general' in self.audio_subtypes or resolved[0] in self.audio_subtypes


#: All boolean capability flags on ModelMeta: subclasses declare them as class attributes (e.g. `supports_audio = True`).
#: Derived from the default value types, so adding a bool capability needs no `_sync_meta` change.
_BOOL_FIELDS: Tuple[str, ...] = tuple(
    name
    for name, field_info in ModelMeta.__dataclass_fields__.items()
    if isinstance(field_info.default, bool)
)


class CausalLanguageModel(BasicModel):
    '''
    Base class for causal language models, providing the optimised autoregressive generation pipeline (generate / compute_perplexity).

    ## Capability metadata (meta)

    Subclasses declare their own capabilities as class attributes; everything defaults to False:

        class MotifA1(CausalLanguageModel):
            supports_thinking = True          # or override meta = ModelMeta(...) as a whole

        class WhistleA1(CausalLanguageModel):
            supports_audio = True             # audio capability (multimodal)
            audio_subtypes = ('speech',)      # optional sub-types; see AUDIO_SUBTYPES below

    Also readable per instance: `model.meta` / `model.supports_thinking` / `model.supports('image')` /
    `model.supports_audio` / `model.audio_subtypes` / `model.supports_audio_subtype('music')`.

    ## Audio sub-types (audio_subtypes)

    `audio_subtypes` only matters when `supports_audio = True`; it accepts a single string or a collection of strings,
    with values (Chinese aliases accepted) 'speech', 'music' and 'general':

        supports_audio = True                       # -> ('general',) by default
        supports_audio = True; audio_subtypes = 'music'        # -> ('music',)
        supports_audio = True; audio_subtypes = ('speech', 'music')   # -> ('speech', 'music')
        supports_audio = False                      # -> (), sub-types cleared (disabling audio drops them)

    For subclasses that do not declare `supports_audio`, audio_subtypes is always (); 'general' covers the rest.

    ## forward contract (subclasses must honour it)

    `generate()` calls the subclass `forward` with keyword arguments:

        outputs = self.forward(input_ids=..., start_pos=..., past_key_values=...)

    so the `forward` of any CausalLanguageModel subclass **must take `input_ids` as its first argument**
    and accept `start_pos` and `past_key_values` as keyword arguments, returning CausalLanguageModelOutput
    (with `logits` shaped [batch, seq, vocab]). This class validates that contract at subclass creation:
    a subclass whose signature has no `input_ids` (and no `**kwargs` fallback) fails at import time,
    instead of surfacing halfway through a generate() call.
    '''

    # Capability metadata defaults; subclasses can override via `supports_xxx = True` or a whole `meta`.
    meta: ModelMeta = ModelMeta()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._sync_meta()
        cls._validate_forward_contract()

    @classmethod
    def _sync_meta(cls) -> None:
        '''Merge the capabilities declared by the subclass (`supports_*` / `audio_subtypes`) into `meta`.

        When nothing is overridden the parent instance is reused (no extra cost); otherwise a new ModelMeta is built
        so the shared mutable parent object is never mutated.
        '''
        declared = getattr(cls, 'meta', None)
        if declared is not None and not isinstance(declared, ModelMeta):
            raise TypeError(
                f'{cls.__name__}.meta must be a ModelMeta, got {type(declared).__name__}'
            )

        overridden = {
            name: cls.__dict__[name]
            for name in ModelMeta.__dataclass_fields__
            if name in cls.__dict__
        }
        for name in _BOOL_FIELDS:
            if name in overridden and not isinstance(overridden[name], bool):
                raise TypeError(
                    f'{cls.__name__}.{name} must be a bool, got {type(overridden[name]).__name__}'
                )

        if overridden:
            base = declared if declared is not None else ModelMeta()
            values = {name: getattr(base, name) for name in ModelMeta.__dataclass_fields__}
            values.update(overridden)
            try:
                cls.meta = ModelMeta(**values)
            except (TypeError, ValueError) as exc:
                raise type(exc)(f'{cls.__name__}: {exc}') from exc
        elif declared is None:
            cls.meta = ModelMeta()

        # Keep the class attributes in sync with the normalised meta ('music' -> ('music',)),
        # so reading `model.audio_subtypes` on an instance always yields the normalised form.
        cls.audio_subtypes = cls.meta.audio_subtypes

    @classmethod
    def _validate_forward_contract(cls) -> None:
        forward = cls.__dict__.get('forward')
        if forward is None:
            return  # intermediate abstract layers may leave this unimplemented; it must be filled in before instantiation
        try:
            params = inspect.signature(forward).parameters
        except (TypeError, ValueError):
            return  # C extension / uninspectable callable, skip static validation
        names = set(params)
        has_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
        if 'input_ids' not in names and not has_kwargs:
            raise TypeError(
                f'{cls.__name__}.forward must accept `input_ids` as its first '
                f'parameter (CausalLanguageModel contract used by generate()). '
                f'Got signature: {inspect.signature(forward)}'
            )

    # ---- capability queries ----
    @property
    def supports_image(self) -> bool:
        '''Whether image input is supported.'''
        return self.meta.supports_image

    @property
    def supports_thinking(self) -> bool:
        '''Whether thinking (CoT / reasoning segments) is supported.'''
        return self.meta.supports_thinking

    @property
    def supports_tool(self) -> bool:
        '''Whether tool calling is supported.'''
        return self.meta.supports_tool

    @property
    def supports_audio(self) -> bool:
        '''Whether audio input (multimodal) is supported.'''
        return self.meta.supports_audio

    @property
    def audio_subtypes(self) -> Tuple[str, ...]:
        '''Audio sub-types: ('speech',) / ('music',) / ('general',); () when audio is off.'''
        return self.meta.audio_subtypes

    def supports(self, capability: str) -> bool:
        '''Query a capability by name: 'image' / 'thinking' / 'tool' / 'audio' (a `supports_` prefix is accepted).'''
        name = capability[9:] if capability.startswith('supports_') else capability
        field_name = f'supports_{name}'
        if field_name not in ModelMeta.__dataclass_fields__:
            expected = ', '.join(
                repr(field[len('supports_'):]) for field in _BOOL_FIELDS
            )
            raise ValueError(
                f'unknown capability {capability!r}; expected one of {expected}'
            )
        return bool(getattr(self.meta, field_name))

    def supports_audio_subtype(self, subtype: str) -> bool:
        '''Query an audio sub-type by name: 'speech' / 'music' / 'general'.'''
        return self.meta.supports_audio_subtype(subtype)

    # ---- multimodal placeholder parameters (used by utils/generate and utils/service to build a Session) ----
    # Plain-text models leave them None: the placeholder parameters then follow the caller's defaults, as before.
    @property
    def image_patch_size(self) -> Optional[int]:
        '''Patch size used to expand image placeholders (`Session(patch_size=...)`); None for plain-text models.'''
        return None

    @property
    def audio_pool_stride(self) -> Optional[int]:
        '''Pooling stride used to expand audio placeholders (`Session(audio_pool_stride=...)`); None for plain-text models.'''
        return None

    @property
    def audio_num_mel_bins(self) -> Optional[int]:
        '''mel dimension of the audio tower (used when converting waveforms to mel); None for plain-text models.'''
        return None


    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        sampler: Optional[Sampler] = None,
        temperature: float = 0.7,
        eos_token_id: Optional[int] = None,
        past_key_values: Optional[ModelCache] = None,
        constraint: Optional['JSONConstraint'] = None,
        use_decode_graph: bool = False,
    ) -> torch.Tensor:
        '''
        Generate text tokens autoregressively using a prefill-decode pipeline.

        Args:
            input_ids (torch.Tensor): Input prompt token IDs with shape [batch, seq_len].
            max_new_tokens (int): Maximum number of new tokens to generate.
            sampler (Sampler, optional): Instance of Sampler. If None, default Sampler(0.7) is used.
            temperature (float): Sampling temperature for the default Sampler. Only used if `sampler` is None.
            eos_token_id (int, optional): End-of-sequence token ID.
            past_key_values (ModelCache, optional): Cache container to reuse states across decode steps.
            constraint (JSONConstraint, optional): grammar constraint (forces JSON). When given, this method returns a
                sampler copy bound to that constraint, finishing with `eos_token_id` once the JSON is complete. Build it with
                `codon.model.grammar.build_json_constraint`, e.g.:

                    from codon.model.grammar import build_json_constraint
                    c = build_json_constraint(tokenizer, mode='object', eos_token_id=eos_id)
                    model.generate(ids, constraint=c, eos_token_id=eos_id)

            use_decode_graph (bool): when True, capture the single-token decode forward with
                `codon.exp.decode_graph.DecodeGraph` (CUDA only, requires KV caches that support
                `enable_static_window`). Falls back to eager decode when unavailable.

        Returns:
            torch.Tensor: Generated token IDs with shape [batch, seq_len + num_generated].
        '''
        self.eval()
        if sampler is None:
            sampler = Sampler(temperature=temperature)
        if constraint is not None:
            sampler = sampler.with_constraint(constraint, eos_token_id=eos_token_id)
            if eos_token_id is None:
                eos_token_id = constraint.eos_token_id   # the constraint knows which token to finish with

        generated = input_ids.clone()
        
        if past_key_values is None: past_key_values = ModelCache().to(self.device)

        # Pre-allocate the output buffer: per-token `torch.cat` copies the whole history every step (O(T^2) copy
        # plus one allocation per step), which is noticeable for long generations. Here we allocate once and write one column per step.
        prompt_len = generated.shape[1]
        capacity = prompt_len + max(1, int(max_new_tokens))
        buffer = generated.new_empty((generated.shape[0], capacity))
        buffer[:, :prompt_len] = generated
        filled = prompt_len

        with torch.no_grad():
            # 1. Prefill 
            outputs = self.forward(
                input_ids=input_ids,
                start_pos=0,
                past_key_values=past_key_values,
            )

            decode_graph = None
            if use_decode_graph and max_new_tokens > 1:
                if self.device.type == 'cuda' and torch.cuda.is_available():
                    from codon.exp.decode_graph import build_decode_graph_for_model
                    decode_graph = build_decode_graph_for_model(
                        self, past_key_values, capacity,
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

            # 2. Decode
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

    def compute_perplexity(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        '''
        Compute perplexity from logits and target tokens.

        Args:
            logits (torch.Tensor): Model output logits with shape [batch, seq_len, vocab_size].
            targets (torch.Tensor): Target token IDs with shape [batch, seq_len].

        Returns:
            torch.Tensor: Perplexity value (lower is better).
        '''
        batch_size, seq_len, vocab_size = logits.shape

        logits_flat = logits.reshape(batch_size * seq_len, vocab_size)
        targets_flat = targets.reshape(batch_size * seq_len)

        loss = F.cross_entropy(logits_flat, targets_flat, reduction='mean')
        perplexity = torch.exp(loss)

        return perplexity
