import torch
from typing import Union

from codon.utils.session import Session
from codon.utils.tokens  import PackedTokenizer
from codon.utils.media   import (
    modal_config,
    model_modalities,
    normalize_messages,
    has_video_frames,
)

from tqdm import tqdm

def run_sanity_check(model_instance, tokenizer, device, eos_id, step, prompt_text='The') -> str:
    tqdm.write(f'\n[*] Interface (Step {step})...')
    was_training = model_instance.training
    model_instance.eval()
    generated_text = ''
    with torch.no_grad():
        try:
            if hasattr(tokenizer.fast_tokenizer, 'encode'):
                prompt_ids = tokenizer.fast_tokenizer.encode(prompt_text)
                if not isinstance(prompt_ids, list):
                    prompt_ids = prompt_ids.ids
            else:
                prompt_ids = [0, 1, 2][:3]

            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            generated_ids = model_instance.generate(
                prompt_tensor,
                max_new_tokens=50,
                temperature=0.8,
                eos_token_id=eos_id,
            )
            generated_text = tokenizer.fast_tokenizer.decode(
                generated_ids[0].cpu().numpy().tolist()
            )
            tqdm.write(f'[*] Output: {generated_text}\n')
        except Exception as e:
            tqdm.write(f'[!] Failed: {e}\n')
        finally:
            # Restore only if it was training before, so an externally eval-ing model is not switched back to train.
            if was_training:
                model_instance.train()

        return generated_text


def run_chat_turn(
    model_instance,
    tokenizer: PackedTokenizer,
    device,
    step: int,
    user_prompt: Union[str, list] = 'Hello.',
    system_prompt: str = 'You are a helpful assistant.',
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = None,
    enable_thinking: bool = False,
    eos_token: str = '[im_end]',
    print_full: bool = False,
):
    '''
    Run a single-turn chat against the model using the Session / chat-template stack.

    Builds: [system] system_prompt -> [user] user_prompt -> [model] (generation prompt).
    Generates up to `max_new_tokens` and decodes only the assistant's response.

    Args:
        model_instance (CausalLanguageModel): The LM. Must implement `.generate(...)`.
        tokenizer (PackedTokenizer): The packed tokenizer with chat template.
        device (torch.device | str): Target device for the prompt tensor.
        step (int): Current training step, for log prefix.
        user_prompt (str | list): text, or a codon.j2 style multimodal content list
            (`{'type': 'image', 'image': <tensor / path / base64>}` / `{'type': 'audio', 'audio': mel}`);
            media payloads are decoded by `codon.utils.media`, and a model without that modality capability raises UnsupportedModalityError.
        system_prompt (str): System persona/instruction.
        max_new_tokens (int): Generation budget.
        temperature (float): Sampling temperature.
        top_k (int, optional): If set, top-k truncation.
        enable_thinking (bool): Whether to open a [cot_start] section before content.
        eos_token (str): Special token whose id is used as the eos signal.
        print_full (bool): If True, also print the full decoded sequence (incl. prompt).
    '''
    print(f'\n[*] Chat turn (Step {step})...')
    model_instance.eval()

    was_training = model_instance.training
    try:
        # Build the prompt via Session so the chat template is faithfully reproduced.
        # Modality placeholder parameters (patch size / audio pooling stride / mel bins) are derived from the model.
        patch_size, audio_pool_stride, num_mel_bins = modal_config(model_instance)
        capabilities = model_modalities(model_instance)

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user',   'content': user_prompt},
        ]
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
            video_capab=has_video_frames(messages),
        )
        session.add_messages(messages)
        session.add_generation_prompt(enable_thinking=enable_thinking)

        tensors = session.to_tensors(device=device, batch_dim=True)
        prompt_ids = tensors['input_ids'][0].detach().cpu().tolist()
        prompt_tensor = tensors['input_ids']
        prompt_len = int(prompt_tensor.shape[1])

        # Modalities are injected at prefill only; normalize_messages has already rejected them when the model lacks the capability.
        modal_kwargs = {}
        if len(tensors['images']) > 0:
            modal_kwargs['images'] = tensors['images']
            modal_kwargs['image_patch_indices'] = tensors['image_patch_indices']
        if len(tensors['audios']) > 0:
            modal_kwargs['audios'] = tensors['audios']
            modal_kwargs['audio_patch_indices'] = tensors['audio_patch_indices']
        for name in ('action', 'proprio', 'tactile'):
            items = tensors[f'{name}s']
            if len(items) > 0:
                modal_kwargs[f'{name}s'] = items
                modal_kwargs[f'{name}_patch_indices'] = tensors[f'{name}_patch_indices']
        if modal_kwargs:
            modal_kwargs['mask'] = tensors['attention_mask']

        # Special tokens are resolved by logical name: both A1's [im_end] and A2/chord's <|im_end|> can be found
        eos_id = session.token_id(eos_token)

        sampler = None
        if top_k is not None:   # CausalLanguageModel.generate has no top_k argument, use the sampler instead
            from codon.model.sampler import Sampler
            sampler = Sampler(temperature=temperature, top_k=top_k)
        with torch.no_grad():
            generated = model_instance.generate(
                prompt_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                sampler=sampler,
                eos_token_id=eos_id,
                **modal_kwargs,
            )

        full_ids = generated[0].detach().cpu().tolist()
        new_ids  = full_ids[prompt_len:]

        # Strip a trailing eos for cleaner display, but keep it in raw output.
        display_ids = new_ids[:-1] if (new_ids and new_ids[-1] == eos_id) else new_ids

        reply = tokenizer.decode(display_ids, skip_special_tokens=False)

        print(f'[*] User    : {user_prompt if isinstance(user_prompt, str) else "[multimodal]"}')
        print(f'[*] Assistant: {reply}')
        if print_full:
            full_text = tokenizer.decode(full_ids, skip_special_tokens=False)
            print(f'[*] Full    : {full_text}')
        print(f'[*] Stats   : prompt={prompt_len} tok, generated={len(new_ids)} tok\n')

        return {
            'prompt_ids':    prompt_ids,
            'generated_ids': new_ids,
            'reply':         reply,
        }

    except Exception as e:
        print(f'[!] Failed: {e}\n')
        return None
    finally:
        if was_training:
            model_instance.train()