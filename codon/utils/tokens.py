import json
import os
import zipfile
import copy
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from tokenizers  import Tokenizer, pre_tokenizers, decoders, normalizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from transformers import PreTrainedTokenizerFast

from typing import Union, Optional, Generator, Any, List, Dict, Tuple

from codon.mixins import RemoteResourceMixin


@dataclass
class TokenizerTrainerResult:
    '''
    Result of the tokenizer trainer creation.

    Attributes:
        tokenizer (Tokenizer): The configured tokenizer instance.
        trainer (BpeTrainer): The configured BPE trainer instance.
    '''
    tokenizer: Tokenizer
    trainer: BpeTrainer

    def train_from_iterator(self, iter: Generator) -> 'TokenizerTrainerResult':
        self.tokenizer.train_from_iterator(iter, self.trainer)
        return self
    
    @property
    def packed_tokenizer(self) -> 'PackedTokenizer':
        return PackedTokenizer(
            tokenizer=self.tokenizer
        )


@dataclass
class TokenCompression:
    '''
    A many-to-one token-id remapping used by Engram's tokenizer compression.

    The mapping is derived from the *textual* content of every token: tokens
    whose normalized text is identical (e.g. ``A`` / ``a`` / `` a``) are mapped
    to the same compressed id. Special tokens are kept in their own classes so
    that BOS/EOS/PAD semantics are never merged into ordinary text.

    Attributes:
        mapping: LongTensor of shape ``[raw_vocab_size]``. ``mapping[i]`` is the
            compressed id of raw token id ``i``.
        compressed_vocab_size: Number of distinct compressed ids.
        merges: ``compressed_id -> [raw ids]`` for classes with more than one
            member. Useful for inspection / exporting the equivalence classes.
        texts: ``compressed_id -> normalized text label`` (special and empty
            tokens keep their raw token string as label).
        special_ids: Raw ids that were treated as special (never text-merged).
        use_nfkc / lower / strip: Normalization flags used to build the mapping.
    '''
    mapping: Any
    compressed_vocab_size: int
    merges: Dict[int, List[int]] = field(default_factory=dict)
    texts: Dict[int, str] = field(default_factory=dict)
    special_ids: Tuple[int, ...] = ()
    use_nfkc: bool = True
    lower: bool = True
    strip: bool = True
    # Per-device cache of the remap tensor for apply_token_compression_to_batch.
    _mapping_cache: Dict[Any, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def vocab_size(self) -> int:
        return int(self.mapping.numel())

    @property
    def compression_rate(self) -> float:
        '''
        Fraction of vocabulary entries removed by the remapping (0.0 - 1.0).
        '''
        if self.vocab_size == 0:
            return 0.0
        return 1.0 - (self.compressed_vocab_size / self.vocab_size)

    def save(self, path: str) -> 'TokenCompression':
        import torch
        torch.save({
            'mapping': self.mapping.cpu(),
            'compressed_vocab_size': self.compressed_vocab_size,
            'merges': self.merges,
            'texts': self.texts,
            'special_ids': self.special_ids,
            'use_nfkc': self.use_nfkc,
            'lower': self.lower,
            'strip': self.strip,
        }, path)
        return self

    @classmethod
    def load(cls, path: str) -> 'TokenCompression':
        import torch
        data = torch.load(path, map_location='cpu', weights_only=False)
        return cls(**data)

    def __repr__(self) -> str:
        return (
            f'TokenCompression(vocab_size={self.vocab_size}, '
            f'compressed_vocab_size={self.compressed_vocab_size}, '
            f'compression_rate={self.compression_rate:.2%}, '
            f'merged_classes={len(self.merges)})'
        )


def apply_token_compression_to_batch(
    data: Any,
    compression: TokenCompression,
    key: str = 'input_ids',
    inplace: bool = False,
) -> Any:
    '''
    Map token ids of a batch onto ``compression``'s compressed vocabulary.

    This is the data-side half of Engram tokenizer compression: run it once in
    the collator (or before the first model call) so the model does not repeat
    the remap in every Engram layer. ``data`` may be a tensor or a mapping such
    as ``{'input_ids': ..., 'labels': ...}``. The mapping itself is tiny and is
    moved to the ids' device on the fly.
    '''
    import torch

    if not isinstance(compression, TokenCompression):
        raise TypeError(f'expected TokenCompression, got {type(compression)!r}')

    def remap(ids):
        if not torch.is_tensor(ids):
            raise TypeError('token ids must be a torch.Tensor')
        mapping = compression.mapping
        key = (id(mapping), mapping._version, ids.device)
        cache = compression._mapping_cache
        cached = cache.get(key)
        if cached is None:
            cached = mapping.to(ids.device)
            cache.clear()
            cache[key] = cached
        return cached[ids]

    if torch.is_tensor(data):
        return remap(data)
    if isinstance(data, dict):
        out = data if inplace else dict(data)
        if key in out:
            out[key] = remap(out[key])
        return out
    raise TypeError(f'unsupported batch type {type(data)!r}; pass a tensor or a dict')


def create_tokenizer_trainer(
    unk_token: str='[unk]',
    vocab_size: int=32000,
    special_tokens: list[str]=[],
    use_norm: bool = True,
    use_nfc: bool = True
) -> TokenizerTrainerResult:
    '''
    Creates a BPE Tokenizer trainer.

    Configures and returns a tokenizer trainer object for training BPE (Byte-Pair Encoding) models.
    The trainer is pre-configured with NFKC normalization, digit splitting, and byte-level pre-tokenization.

    Args:
        unk_token (str): Identifier for unknown tokens. Defaults to '[unk]'.
        vocab_size (int): Target vocabulary size. Defaults to 32000.
        special_tokens (list[str]): List of special tokens.
            Defaults to base_special_tokens, including core, chat, reasoning, code, tool, and multimodal tokens.

    Returns:
        TokenizerTrainerResult: A dataclass containing the tokenizer and trainer instances.
    '''
    tokenizer = Tokenizer(BPE(unk_token=unk_token))

    if use_norm:
        tokenizer.normalizer = normalizers.NFC() if use_nfc else normalizers.NFKC()

    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(
            add_prefix_space=False,
            use_regex=True
        )
    ])

    tokenizer.decoder = decoders.ByteLevel()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        max_token_length=32,
        min_frequency=10
    )

    return TokenizerTrainerResult(tokenizer=tokenizer, trainer=trainer)


class PackedTokenizer(RemoteResourceMixin):
    SAVE_EXTENSION = '.ctok'

    def __init__(
        self, 
        tokenizer: Optional[Union[Tokenizer, str]] = None,
        safe_escape: str = '[unused_42]',
        safe_rules: Optional[Dict[str, str]] = None
    ):
        self._tokenizer: Optional[Tokenizer] = None
        self._fast_tokenizer: Optional[PreTrainedTokenizerFast] = None
        self.config = {}
        self.template = ''
        
        self.extra_files: Dict[str, bytes] = {}

        self.safe_escape = safe_escape
        self.safe_escape_id: int = None
        
        self.safe_rules: Dict[str, str] = safe_rules or {
            ']': '{safe}]',
            '[': '[{safe}',
            '|': '{safe}|{safe}'
        }
        # Bounded cache of single pure-text message encodings. SFT datasets
        # frequently repeat the same system prompt (and sometimes user turns)
        # across thousands of samples; caching the rendered token ids avoids
        # re-running the Jinja chat template and BPE encoding for each sample.
        self._message_cache: 'OrderedDict[Any, Tuple[int, ...]]' = OrderedDict()
        self._message_cache_limit = 1024
        self._message_cache_lock = threading.Lock()

        if isinstance(tokenizer, str):
            self.load(tokenizer)
        elif isinstance(tokenizer, Tokenizer):
            self._tokenizer = tokenizer
            self._update_fast_tokenizer()

    def _clear_message_cache(self) -> None:
        cache = getattr(self, '_message_cache', None)
        if cache is None:
            return
        with self._message_cache_lock:
            cache.clear()

    def _update_fast_tokenizer(self) -> None:
        '''
        Updates the cached PreTrainedTokenizerFast instance.
        '''
        if self._tokenizer is None:
            self._fast_tokenizer = None
            return

        self._fast_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=self._tokenizer,
            unk_token=self.config.get('unk_token'),
            pad_token=self.config.get('pad_token'),
            bos_token=self.config.get('bos_token'),
            eos_token=self.config.get('eos_token'),
            chat_template=self.template,
            clean_up_tokenization_spaces=False
        )
        self._clear_message_cache()
    
    def set_chat_template(self, template: str) -> 'PackedTokenizer':
        if not isinstance(template, str):
            raise TypeError(f'template must be str, got {type(template).__name__}')
        self.template = template
        self._update_fast_tokenizer()
        return self

    def set_eos(self, eos: str) -> bool:
        if self._tokenizer.token_to_id(eos) is not None:
            self.config['eos_token'] = eos
            return True
        return False

    @property
    def token_eos(self) -> Optional[str]:
        return self.config.get('eos_token', None)

    def set_pad(self, pad: str) -> bool:
        if self._tokenizer.token_to_id(pad) is not None:
            self.config['pad_token'] = pad
            return True
        return False

    @property
    def token_pad(self) -> Optional[str]:
        return self.config.get('pad_token', None)

    @property
    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            raise ValueError("Tokenizer is not loaded.")
        return self._tokenizer
    
    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()
    
    @property
    def fast_tokenizer(self) -> PreTrainedTokenizerFast:
        if self._fast_tokenizer is None:
            raise ValueError('Tokenizer is not loaded.')
        return self._fast_tokenizer
    
    def token_to_id(self, token: str) -> Optional[int]:
        return self._tokenizer.token_to_id(token)
    
    def ensure_escape(self) -> int:
        if self.safe_escape_id is None:
            tid = self._tokenizer.token_to_id(self.safe_escape)
            if tid is None:
                raise ValueError(f'Escape token {self.safe_escape} not found in vocab.')
            self.safe_escape_id = tid
        return self.safe_escape_id

    def _apply_safe_rules(self, text: str) -> str:
        for old, new in self.safe_rules.items():
            text = text.replace(old, new.format(safe=self.safe_escape))
        return text
    
    def _sanitize_content(self, content: Any) -> Any:
        if isinstance(content, str):
            return self._apply_safe_rules(content)
        elif isinstance(content, list):
            return [
                {**item, 'text': self._sanitize_content(item['text'])}
                if isinstance(item, dict) and item.get('type') == 'text' and 'text' in item
                else item
                for item in content
            ]
        return content
        
    def apply_chat_template(
        self, 
        messages: List[Dict[str, Any]], 
        add_generation_prompt: bool = True,
        **kwargs
    ) -> List[int]:
        escape_id = self.ensure_escape()
        cache_key = self._message_cache_key(messages, add_generation_prompt, kwargs)
        if cache_key is not None:
            with self._message_cache_lock:
                cached = self._message_cache.get(cache_key)
                if cached is not None:
                    self._message_cache.move_to_end(cache_key)
                    return list(cached)

        # Only shallow-copy the outer containers: sanitizing rebuilds content
        # lists/dicts, so caller-owned message objects (and any multimodal
        # tensors nested in non-text blocks) are never mutated or deep-copied.
        safe_messages = []
        for msg in messages:
            if isinstance(msg, dict) and 'content' in msg:
                content = msg['content']
                if isinstance(content, str):
                    safe_messages.append({**msg, 'content': self._sanitize_content(content)})
                elif isinstance(content, list):
                    changed = any(
                        isinstance(item, dict) and item.get('type') == 'text' and 'text' in item
                        for item in content
                    )
                    safe_messages.append(
                        {**msg, 'content': self._sanitize_content(content)} if changed else msg
                    )
                else:
                    safe_messages.append(msg)
            else:
                safe_messages.append(msg)
        
        kwargs.pop('tokenize', None)
        
        raw = self.fast_tokenizer.apply_chat_template(
            safe_messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            **kwargs
        )
        
        if isinstance(raw, dict) or hasattr(raw, 'input_ids'):
            raw = raw['input_ids']
        if raw and isinstance(raw[0], list):
            raw = raw[0]
        
        if escape_id in raw:
            result = [tid for tid in raw if tid != escape_id]
        else:
            result = raw if isinstance(raw, list) else list(raw)

        if cache_key is not None:
            with self._message_cache_lock:
                self._message_cache[cache_key] = tuple(result)
                self._message_cache.move_to_end(cache_key)
                while len(self._message_cache) > self._message_cache_limit:
                    self._message_cache.popitem(last=False)
        return result

    def _message_cache_key(
        self,
        messages: Any,
        add_generation_prompt: bool,
        kwargs: Dict[str, Any],
    ) -> Optional[Tuple[Any, ...]]:
        '''
        Build a cache key for a single pure-text chat message.

        Returns ``None`` when the request contains anything that cannot be
        represented by a stable hashable key (e.g. multimodal content blocks,
        tools schemas or other structured template kwargs). Such requests
        simply go through the uncached path.
        '''
        if isinstance(messages, tuple) or not isinstance(messages, list):
            return None
        if len(messages) != 1 or not isinstance(messages[0], dict):
            return None
        msg = messages[0]
        if not isinstance(msg.get('content'), str):
            return None
        try:
            msg_key = tuple(sorted(msg.items()))
            kw_key = tuple(sorted(kwargs.items()))
            rules_key = tuple(sorted(self.safe_rules.items()))
            key = (msg_key, add_generation_prompt, kw_key, rules_key, self.safe_escape)
            hash(key)
        except (TypeError, ValueError):
            return None
        return key

    def encode(self, text: str, add_special_tokens: bool = False, apply_safe_rule: bool = True, **kwargs) -> List[int]:
        escape_id = self.ensure_escape()

        safe_text = self._apply_safe_rules(text) if apply_safe_rule else text
        
        raw_ids = self.fast_tokenizer.encode(safe_text, add_special_tokens=add_special_tokens, **kwargs)
        
        if escape_id in raw_ids:
            return [tid for tid in raw_ids if tid != escape_id]
        return raw_ids if isinstance(raw_ids, list) else list(raw_ids)
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        return self.fast_tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def token_text(self, token_id: int) -> str:
        '''
        Decodes a single token id with the raw ``tokenizers`` backend.

        Unlike ``decode([token_id])`` on the fast tokenizer this does not run
        cleanup and is safe for special tokens. A replacement character (or an
        empty result) means the lone token does not form valid UTF-8 text; such
        tokens are treated as non-mergeable by ``build_token_compression``.
        '''
        return self.tokenizer.decode([int(token_id)], skip_special_tokens=False)

    def _special_token_ids(self) -> set:
        special = set()
        try:
            special.update(self.tokenizer.get_added_tokens_decoder().keys())
        except Exception:
            pass

        # Model-level specials such as the BPE/WordLevel unknown token are not
        # reported by get_added_tokens_decoder().
        try:
            model_unk = getattr(self.tokenizer.model, 'unk_token', None)
            if model_unk:
                tid = self.tokenizer.token_to_id(model_unk)
                if tid is not None:
                    special.add(int(tid))
        except Exception:
            pass

        for key in ('unk_token', 'pad_token', 'bos_token', 'eos_token'):
            name = self.config.get(key)
            if name is None:
                continue
            tid = self.tokenizer.token_to_id(name)
            if tid is not None:
                special.add(int(tid))

        # Common special-token spellings, covering tokenizers that do not
        # advertise them through either API above.
        for name in (
            '<unk>', '[unk]', '<pad>', '[pad]', '<bos>', '[bos]',
            '<eos>', '[eos]', '<s>', '</s>', '<sep>', '[sep]', '<cls>', '[cls]',
            '<mask>', '[mask]',
        ):
            tid = self.tokenizer.token_to_id(name)
            if tid is not None:
                special.add(int(tid))
        return special

    def build_token_compression(
        self,
        use_nfkc: bool = True,
        lower: bool = True,
        strip: bool = True,
        verbose: bool = False,
    ) -> 'TokenCompression':
        '''
        Builds the tokenizer compression mapping described in the Engram paper.

        Every non-special token is decoded on its own and the decoded text is
        normalized (NFKC + optional lowercase/strip). Tokens with identical
        normalized text are collapsed into one compressed id, which is
        equivalent to applying a many-to-one map ``P: V -> V'`` before the
        N-gram hash. For a 128k tokenizer this removes roughly 23% of the
        vocabulary (paper: 129280 -> 99116, 23.4% reduction).

        Special tokens and tokens whose standalone decoding is empty/invalid
        UTF-8 are kept in their own single-token classes: partial byte tokens
        would otherwise all collapse onto one ``U+FFFD`` class and pollute the
        lookup table.

        Args:
            use_nfkc: Apply Unicode NFKC normalization.
            lower: Lowercase the normalized text before grouping.
            strip: Strip leading/trailing whitespace before grouping.
            verbose: Print progress every 10000 tokens.

        Returns:
            TokenCompression: The mapping (on CPU, dtype int64) plus metadata.
        '''
        import torch

        if self._tokenizer is None:
            raise ValueError('Tokenizer is not loaded.')

        vocab_size = self.vocab_size
        special_ids = self._special_token_ids()

        # Insertion order follows ascending raw id, so each class's first member
        # (and therefore its canonical id) is the smallest raw id in the class.
        groups: Dict[Any, List[int]] = {}
        labels: Dict[Any, str] = {}

        for raw_id in range(vocab_size):
            if raw_id in special_ids:
                key = ('special', raw_id)
                label = self.tokenizer.id_to_token(raw_id) or f'<special:{raw_id}>'
            else:
                text = self.token_text(raw_id)
                if not text or '\ufffd' in text:
                    # Invalid / empty standalone decoding: keep unique.
                    key = ('invalid', raw_id)
                    label = self.tokenizer.id_to_token(raw_id) or ''
                else:
                    if use_nfkc:
                        text = unicodedata.normalize('NFKC', text)
                    if lower:
                        text = text.lower()
                    if strip:
                        text = text.strip()
                    if not text:
                        key = ('empty', raw_id)
                        label = ''
                    else:
                        key = text
                        label = text

            groups.setdefault(key, []).append(raw_id)
            labels[key] = label
            if verbose and (raw_id + 1) % 10000 == 0:
                print(f'[token-compression] scanned {raw_id + 1}/{vocab_size}', flush=True)

        mapping = torch.empty(vocab_size, dtype=torch.long)
        merges: Dict[int, List[int]] = {}
        texts: Dict[int, str] = {}

        for compressed_id, (key, members) in enumerate(groups.items()):
            mapping[torch.tensor(members, dtype=torch.long)] = compressed_id
            texts[compressed_id] = labels[key]
            if len(members) > 1:
                merges[compressed_id] = members

        return TokenCompression(
            mapping=mapping,
            compressed_vocab_size=len(groups),
            merges=merges,
            texts=texts,
            special_ids=tuple(sorted(special_ids)),
            use_nfkc=use_nfkc,
            lower=lower,
            strip=strip,
        )

    def add_file(self, name: str, data: Union[str, bytes]) -> 'PackedTokenizer':
        if isinstance(data, str):
            data = data.encode('utf-8')
        self.extra_files[name] = data
        return self

    def get_file(self, name: str) -> Optional[bytes]:
        return self.extra_files.get(name)

    def save(self, path: str) -> 'PackedTokenizer':
        '''
        Save the packed tokenizer as a zip archive.

        `.ctok` is the recommended suffix; `.zip` is still accepted for
        compatibility. If `path` has no suffix, `.ctok` is appended.
        '''
        if self._tokenizer is None:
            raise ValueError('No tokenizer to save.')

        path = os.fspath(path)
        if not os.path.splitext(path)[1]:
            path = f'{path}{self.SAVE_EXTENSION}'

        reserved_files = {
            'tokenizer.json', 
            'tokenizer_config.json', 
            'chat_template.jinja', 
            'safe_rules.json', 
            'safe_escape.txt'
        }

        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            # Save tokenizer.json
            z.writestr('tokenizer.json', self._tokenizer.to_str())
            
            # Save tokenizer_config.json
            z.writestr('tokenizer_config.json', json.dumps(self.config, indent=2))
            
            # Save chat_template.jinja
            z.writestr('chat_template.jinja', self.template)
            
            # Save safe rules and escape token
            z.writestr('safe_rules.json', json.dumps(self.safe_rules, indent=2))
            z.writestr('safe_escape.txt', self.safe_escape)

            # Save extra arbitrary files
            for name, data in self.extra_files.items():
                if name in reserved_files:
                    raise ValueError(f'Cannot use reserved file name for extra files: {name}')
                z.writestr(name, data)
            
        return self
    
    def load(self, path: str) -> 'PackedTokenizer':
        '''Load a saved tokenizer from a `.ctok` (or legacy `.zip`) archive.'''
        if not os.path.exists(path):
            raise FileNotFoundError(f'File not found: {path}')

        reserved_files = {
            'tokenizer.json', 
            'tokenizer_config.json', 
            'chat_template.jinja', 
            'safe_rules.json', 
            'safe_escape.txt'
        }

        with zipfile.ZipFile(path, 'r') as z:
            file_list = z.namelist()
            
            # Helper to find file in zip (ignoring directory prefix if any)
            def find_file(name):
                for f in file_list:
                    if f == name or f.endswith(f'/{name}'):
                        return f
                return None

            # Load tokenizer.json
            tokenizer_file = find_file('tokenizer.json')
            if tokenizer_file:
                tokenizer_json = z.read(tokenizer_file).decode('utf-8')
                self._tokenizer = Tokenizer.from_str(tokenizer_json)
            else:
                raise ValueError("tokenizer.json not found in zip file")

            # Load tokenizer_config.json
            config_file = find_file('tokenizer_config.json')
            if config_file:
                config_json = z.read(config_file).decode('utf-8')
                self.config = json.loads(config_json)

            # Load chat_template.jinja
            template_file = find_file('chat_template.jinja')
            if template_file:
                self.template = z.read(template_file).decode('utf-8')

            # Load safe_rules.json
            rules_file = find_file('safe_rules.json')
            if rules_file:
                rules_json = z.read(rules_file).decode('utf-8')
                self.safe_rules = json.loads(rules_json)

            # Load safe_escape.txt
            escape_file = find_file('safe_escape.txt')
            if escape_file:
                self.safe_escape = z.read(escape_file).decode('utf-8')
                self.safe_escape_id = None  # Reset cache

            # Load extra arbitrary files
            self.extra_files = {}
            for f in file_list:
                base_name = f.split('/')[-1]
                if base_name and base_name not in reserved_files:
                    self.extra_files[f] = z.read(f)

        self._update_fast_tokenizer()
        return self
