from typing import Generator, List, Dict, Optional, Any
from dataclasses import dataclass
import torch

from codon.utils.tokens  import PackedTokenizer
from codon.utils.session import Session
from codon.utils.media   import (
    modal_config,
    model_modalities,
    normalize_messages,
    has_video_frames,
)
from codon.model.types.language import CausalLanguageModel
from codon.model.sampler import Sampler
from codon.model.cache import ModelCache
from codon.model.grammar import constraint_from_response_format


@dataclass
class ChatChunk:
    '''
    A data chunk returned during streaming generation.

    Attributes:
        content (str): The decoded text fragment from the current step.
        is_cot (bool): Whether the current fragment belongs to the Chain of Thought (thinking process).
        cot_ended (bool): Whether the thinking process has just ended, typically used to trigger UI rendering logic like line breaks.
        finish_reason (str, optional): given only on the last chunk: 'stop' (finished normally; with forced JSON this means
            the JSON is complete) or 'length' (token budget exhausted / incomplete JSON - the caller should raise the budget and retry).
    '''
    content: str
    is_cot: bool
    cot_ended: bool
    finish_reason: Optional[str] = None


def _chat_stream(
    model: CausalLanguageModel,
    tokenizer: PackedTokenizer,
    device: torch.device,
    messages: List[Dict[str, Any]],
    max_new_tokens: int = 1024,
    temperature: float = 0.3,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    enable_thinking: bool = True,
    response_format: Optional[Dict[str, Any]] = None,
    patch_size: Optional[int] = None,
    audio_pool_stride: Optional[int] = None,
    num_mel_bins: Optional[int] = None,
    use_decode_graph: bool = False,
) -> Generator[ChatChunk, None, None]:
    '''
    Generates chat responses in a streaming fashion.

    This function supports Chain of Thought (CoT) state detection and incremental
    KV cache management for efficient decoding.

    Args:
        model (CausalLanguageModel): The causal language model used for text generation.
        tokenizer (PackedTokenizer): The tokenizer for encoding inputs and decoding outputs.
        device (torch.device): The device (CPU/CUDA) where the model computation is executed.
        messages (List[Dict[str, Any]]): A list of dialogue messages, where each message is a
            dictionary containing 'role' and 'content'. `content` may be a string, or a
            codon.j2 style multimodal list:
                [{'type': 'text', 'text': ...},
                 {'type': 'image', 'image': <tensor / path / base64 / data URL / PIL / ndarray>},
                 {'type': 'audio', 'audio': <mel tensor / .npy / .pt / wav waveform>}]
            OpenAI style `image_url` / `input_audio` items are accepted too; media payloads are decoded into
            tensors by `codon.utils.media`, and a model that has not declared the modality capability raises
            `codon.utils.media.UnsupportedModalityError`.
        max_new_tokens (int): The maximum number of new tokens to generate. Defaults to 1024.
        temperature (float): Sampling temperature. Defaults to 0.3.
        top_k (Optional[int]): The number of highest probability vocabulary tokens to keep for top-k filtering. Defaults to None.
        top_p (Optional[float]): Nucleus filtering probability threshold. Defaults to None.
        enable_thinking (bool): Whether to open a [cot_start] section before the content. Defaults to True.
            When the vocab has no "thinking segment end" token this degrades to no thinking (generation/constraints begin at the answer).
        response_format (dict, optional): OpenAI style forced-JSON configuration:
            `{'type': 'json_object'}` / `{'type': 'json'}` / `{'type': 'json_array'}` /
            `{'type': 'json_schema', 'json_schema': {'schema': {...}}}` / `{'type': 'text'}`.
            When enabled it applies to the **answer segment only** (after [cot_end] / <|thought_end|>): thinking is free,
            while the answer segment is constrained to valid JSON (with a schema, key names / required / types / enum are constrained too).
            Invalid configuration raises ValueError / UnsupportedSchemaError.
        patch_size (int, optional): patch size used to expand image placeholders. Defaults to the model's
            `image_patch_size` (16 for MotifChord / DINOv3); plain-text models fall back to 12.
        audio_pool_stride (int, optional): pooling stride used to expand audio placeholders; defaults to the model's
            `audio_pool_stride` (8 for MotifChord / Whisper Tiny + pool 8).
        num_mel_bins (int, optional): mel dimension when converting waveforms; defaults to the model's `audio_num_mel_bins` (80).
        use_decode_graph (bool): when True, capture the single-token decode step with
            `codon.exp.decode_graph.DecodeGraph` (CUDA only, static KV-window caches). Falls back
            to eager decode when unavailable. Chat's per-token sampling and text decoding stay
            outside the graph.

    Notes:
        Special tokens are always resolved by logical name through `Session`, so both the A1 vocab (`[cot_end]` / `[im_end]`) and
        the A2 / chord vocab (`<|thought_end|>` / `<|tool_name_divider|>` / `<|im_end|>`) work.
        With forced JSON, structural tokens (tool calls, modalities, delimiters) are outside the constrained vocab, so the answer can only be plain JSON.

        Modalities are injected during prefill only (`x[b, *_patch_indices] = modality features`, sequence length unchanged);
        decode steps are fed new tokens only, matching the placeholder convention of `CausalLanguageModel.forward`.

    Yields:
        ChatChunk: Generated text chunks containing content and Chain of Thought states.
    '''
    capabilities = model_modalities(model)
    default_patch_size, default_audio_stride, default_mel_bins = modal_config(model)
    patch_size = default_patch_size if patch_size is None else int(patch_size)
    audio_pool_stride = default_audio_stride if audio_pool_stride is None else int(audio_pool_stride)
    num_mel_bins = default_mel_bins if num_mel_bins is None else int(num_mel_bins)

    # Media payloads -> tensors; a model without the declared capability raises here instead of feeding unk tokens to the model.
    messages = normalize_messages(
        messages,
        image_capab=capabilities['image'],
        audio_capab=capabilities['audio'],
        video_capab=capabilities['video'],
        num_mel_bins=num_mel_bins,
    )

    session = Session(
        tokenizer,
        patch_size=patch_size,
        audio_pool_stride=audio_pool_stride,
        # Per-frame video (video + frames) reuses the image tower; the template needs video_capab to render frames
        video_capab=has_video_frames(messages),
    )

    # Special tokens are always resolved through Session's logical names: the A1 vocab uses [cot_end] / [im_end],
    # while A2 (codon/res style, e.g. chord.zip) uses <|thought_end|> / <|im_end|>; both work.
    cot_start_id = session.token_id('cot_start')
    cot_end_id = session.token_id('cot_end')
    im_end_id = session.token_id('im_end')
    pad_id = session.token_id('pad')
    special_ids = session.special_ids()

    if im_end_id is None:                      # a vocab without im_end falls back to the configured eos
        eos_name = tokenizer.token_eos
        im_end_id = tokenizer.token_to_id(eos_name) if eos_name else None
        if im_end_id is not None:
            special_ids.add(im_end_id)

    # A vocab without a "thinking segment end" token has no segment to skip: constrain from the start of the answer.
    thinking = bool(enable_thinking and cot_end_id is not None)

    session.add_messages(messages)
    session.add_generation_prompt(enable_thinking=thinking)
    
    tensors = session.to_tensors(device=device, batch_dim=True)
    input_ids = tensors['input_ids']

    # Pass modality keywords to forward only when modalities are really present: a plain-text model's forward may not accept them.
    modal_kwargs: Dict[str, Any] = {}
    if len(tensors['images']) > 0:
        modal_kwargs['images'] = tensors['images']
        modal_kwargs['image_patch_indices'] = tensors['image_patch_indices']
    if len(tensors['audios']) > 0:
        modal_kwargs['audios'] = tensors['audios']
        modal_kwargs['audio_patch_indices'] = tensors['audio_patch_indices']
    # Continuous-vector modalities (action / proprioception / tactile): written in place at prefill
    for name in ('action', 'proprio', 'tactile'):
        items = tensors[f'{name}s']
        if len(items) > 0:
            modal_kwargs[f'{name}s'] = items
            modal_kwargs[f'{name}_patch_indices'] = tensors[f'{name}_patch_indices']
    if modal_kwargs:
        modal_kwargs['mask'] = tensors['attention_mask']

    sampler = Sampler(temperature=temperature, top_k=top_k, top_p=top_p)
    
    kv_cache = ModelCache()
    kv_cache.to(device)

    generated = input_ids.clone()
    # Pre-allocate the output buffer: it is only needed to look back for the repetition penalty, and per-token `torch.cat` would copy the whole
    # history repeatedly (O(T^2)), visibly hurting long-reply throughput. Here we allocate once and write one column per step.
    prompt_len = generated.shape[1]
    capacity = prompt_len + max(1, int(max_new_tokens))
    buffer = generated.new_empty((generated.shape[0], capacity))
    buffer[:, :prompt_len] = generated
    filled = prompt_len

    # Forced JSON: the constraint object is bound to the sampler during the answer segment only; thinking stays free.
    constraint = constraint_from_response_format(
        tokenizer, response_format, eos_token_id=im_end_id
    )

    is_cot = thinking
    cot_ended = False

    with torch.no_grad():
        # Prefill (modalities are injected here)
        outputs = model.forward(
            input_ids=input_ids,
            start_pos=0,
            past_key_values=kv_cache,
            **modal_kwargs,
        )
        
        logits = outputs.logits[:, -1, :]
        
        sampler.constraint = constraint if (constraint is not None and not is_cot) else None
        next_token = sampler(logits, input_ids=buffer[:, :filled])
        buffer[:, filled:filled + 1] = next_token
        filled += 1
        
        if outputs.past_key_values is not None:
            kv_cache = outputs.past_key_values

        decode_graph = None
        if use_decode_graph and max_new_tokens > 1:
            if device.type == 'cuda' and torch.cuda.is_available():
                from codon.exp.decode_graph import build_decode_graph_for_model
                kv_capacity = kv_cache.seq_length + max(1, int(max_new_tokens))
                decode_graph = build_decode_graph_for_model(
                    model, kv_cache, kv_capacity,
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
        next_decode_pos = kv_cache.seq_length

        # Decode
        stopped = False
        first_cache = (
            next(iter(kv_cache.layer_caches.values()))
            if len(kv_cache.layer_caches) > 0 else None
        )
        for _ in range(max_new_tokens - 1):
            token_val = next_token.item()

            if token_val == im_end_id or token_val == pad_id:
                stopped = True
                break

            if token_val == cot_start_id:
                is_cot = True
                token_str = ''
            elif token_val == cot_end_id:
                is_cot = False
                cot_ended = True
                token_str = ''
            elif token_val in special_ids:
                token_str = ''                       # structural tokens (tool / modality / delimiters) are not body text
            else:
                token_str = tokenizer.decode([token_val], skip_special_tokens=True)

            if token_str or cot_ended:
                yield ChatChunk(content=token_str, is_cot=is_cot, cot_ended=cot_ended)
                
            if cot_ended: cot_ended = False

            if decode_graph is not None:
                outputs = decode_graph.step(next_token, next_decode_pos)
                next_decode_pos += 1
            else:
                if first_cache is None and len(kv_cache.layer_caches) > 0:
                    first_cache = next(iter(kv_cache.layer_caches.values()))
                current_pos = first_cache.seq_length if first_cache is not None else 0
                outputs = model.forward(
                    input_ids=next_token,
                    start_pos=current_pos,
                    past_key_values=kv_cache,
                )
            if outputs.past_key_values is not None:
                kv_cache = outputs.past_key_values
                first_cache = (
                    next(iter(kv_cache.layer_caches.values()))
                    if len(kv_cache.layer_caches) > 0 else None
                )

            sampler.constraint = constraint if (constraint is not None and not is_cot) else None
            next_token = sampler(outputs.logits[:, -1, :], input_ids=buffer[:, :filled])
            buffer[:, filled:filled + 1] = next_token
            filled += 1

    # The last chunk carries only the finish reason: with forced JSON 'stop' means the document is complete, 'length' means it was truncated by the budget.
    complete = stopped and (constraint is None or constraint.is_complete)
    yield ChatChunk(content='', is_cot=False, cot_ended=False,
                    finish_reason='stop' if complete else 'length')


def chat(
    model: CausalLanguageModel,
    tokenizer: PackedTokenizer,
    device: torch.device,
    messages: List[Dict[str, Any]],
    max_new_tokens: int = 1024,
    temperature: float = 0.3,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    enable_thinking: bool = True,
    response_format: Optional[Dict[str, Any]] = None,
    patch_size: Optional[int] = None,
    audio_pool_stride: Optional[int] = None,
    num_mel_bins: Optional[int] = None,
    use_decode_graph: bool = False,
) -> Generator[ChatChunk, None, None]:
    '''Streaming chat generation; restores the model's training mode when done.'''
    was_training = model.training
    model.eval()
    try:
        yield from _chat_stream(
            model, tokenizer, device, messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            enable_thinking=enable_thinking,
            response_format=response_format,
            patch_size=patch_size,
            audio_pool_stride=audio_pool_stride,
            num_mel_bins=num_mel_bins,
            use_decode_graph=use_decode_graph,
        )
    finally:
        if was_training:
            model.train()


chat.__doc__ = _chat_stream.__doc__
