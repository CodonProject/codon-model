from codon import *
import torch
from torch.utils.checkpoint import checkpoint
from codon.block.transformer import TransformerDenseDecoder
from codon.block.engram import Engram, EngramConfig, share_engram_indices
from codon.block.embedding   import RotaryEmbedding
from codon.utils.tokens      import PackedTokenizer
from codon.model.cache       import ModelCache, build_cache
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput


class MotifA1Tokenizer(PackedTokenizer):
    
    __remote_resource__ = {
        'repo': 'CodonProject/MotifA1-SFT',
        'files': ['motif.vocab'],
        'repo_type': 'model'
    }


class MotifA1(CausalLanguageModel):

    __remote_resource__ = {
        'repo': 'CodonProject/MotifA1-SFT',
        'files': ['MotifA1_SFT.safetensors'],
        'repo_type': 'model'
    }

    supports_thinking = True

    def __init__(
        self,
        vocab_size: int = 2**13,
        model_dim: int = 768,
        num_layers: int = 16,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        dropout: float = 0.1,
        tie_weights: bool = True,
        engram_layers: Optional[List[int]] = None,
        engram_config: Optional[EngramConfig] = None,
        engram_kwargs: Optional[dict] = None,
        attn_fuse_qkv: bool = False,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.model_dim = model_dim
        self.gradient_checkpointing = bool(grad_checkpointing)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.token_emb = nn.Embedding(vocab_size, model_dim)
        self.position_emb = RotaryEmbedding(model_dim // num_heads)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.ModuleList([
            TransformerDenseDecoder(
                model_dim=model_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                use_qk_norm=True,
                use_attn_gate=False,
                use_swiglu=True,
                dropout=dropout,
                attn_bias=False,
                attn_type='mha',
                attn_fuse_qkv=attn_fuse_qkv,
                idx=str(idx)
            )
            for idx in range(num_layers)
        ])

        self.norm = nn.RMSNorm(model_dim)
        self.proj_out = nn.Linear(model_dim, vocab_size, bias=False)

        if tie_weights:
            self.proj_out.weight = self.token_emb.weight

        self.apply(self._init_weights)

        # Engram is created after the backbone is initialised: this avoids self.apply(_init_weights)
        # overwriting its zero initialisation (W_V/conv) and its custom table initialisation.
        self.engram_layers = [int(i) for i in (engram_layers or [])]
        self.engrams = nn.ModuleDict()
        for index in self.engram_layers:
            if not 0 <= index < num_layers:
                raise ValueError(
                    f'engram_layers index {index} out of range [0, {num_layers})'
                )
            config = engram_config or EngramConfig(
                vocab_size=vocab_size, hidden_size=model_dim,
                **(engram_kwargs or {}),
            )
            self.engrams[str(index)] = Engram(config)
    
    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                torch.nn.init.zeros_(module.weight[module.padding_idx])

    def load(self, path, strict=False):
        if isinstance(path, str) and path.endswith('.safetensors'):
            try:
                from safetensors.torch import load_file
                raw = load_file(path)
            except Exception as e:
                print(f'[MotifA1] failed to read {path}: {e}; falling back to the default load')
                return super().load(path, strict=strict)

            mapped = self._adapt_legacy_state_dict(raw)
            if mapped is not None:
                missing = [k for k in self.state_dict() if k not in mapped]
                if missing:
                    msg = 'could not parse the weights from the checkpoint: ' + ', '.join(missing)
                    if strict:
                        raise RuntimeError(f'[MotifA1] {msg}')
                    print(f'[MotifA1] warning: {msg}')
                self.load_state_dict(mapped, strict=strict)
                print(f'[MotifA1] reordered and loaded from the legacy checkpoint layout: {path}')
                return self
        return super().load(path, strict=strict)

    def _adapt_legacy_state_dict(self, raw):
        '''Losslessly map a legacy checkpoint (separate gate/up + decoder norms named weight) onto the current structure.
        Returns None when the file already matches the current structure (fused gate_up_proj), deferring to the default load.'''
        expected = self.state_dict()
        exp_keys = set(expected)

        need_split_merge = (
            any(k.endswith('.mlp.gate_up_proj.weight') for k in exp_keys)
            and any(k.endswith('.mlp.up_proj.weight') or k.endswith('.mlp.gate_proj.weight') for k in raw)
            and not any(k.endswith('.mlp.gate_up_proj.weight') for k in raw)
        )
        if not need_split_merge:
            return None

        def source_for(model_key):
            if model_key in raw:
                return raw[model_key]
            # when tied, token_emb only writes one copy of proj_out
            if model_key == 'token_emb.weight' and 'proj_out.weight' in raw:
                return raw['proj_out.weight']
            # decoder-layer RMSNorm: .gamma <- legacy .weight (top-level/attention norms are torch nn.RMSNorm, whose key is already weight and matches by name)
            if model_key.endswith('.attn_norm.gamma') or model_key.endswith('.fn_norm.gamma'):
                alt = model_key.rsplit('.', 1)[0] + '.weight'
                if alt in raw:
                    return raw[alt]
            # fused MLP: gate_up_proj <- up_proj + gate_proj (up first, consistent with the SwiGLU split semantics)
            suf = '.mlp.gate_up_proj.weight'
            if model_key.endswith(suf):
                pre = model_key[:-len(suf)]
                up = raw.get(pre + '.mlp.up_proj.weight')
                ga = raw.get(pre + '.mlp.gate_proj.weight')
                if up is not None and ga is not None:
                    return torch.cat([up, ga], dim=0)
            return None

        mapped = {}
        for k in exp_keys:
            v = source_for(k)
            if v is not None:
                mapped[k] = v
        return mapped

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor = None,
        start_pos: Union[int, torch.Tensor] = 0,
        past_key_values: Optional[ModelCache] = None,
        output_attentions: bool = False,
        document_ids: Optional[torch.Tensor] = None,
        return_last_hidden: bool = False,
    ) -> CausalLanguageModelOutput:
        x = self.token_emb(input_ids)
        x = self.dropout(x)

        # Layers with identically-configured Engrams share one hash pass.
        shared_indices = None
        if len(self.engrams) > 1:
            try:
                shared_indices = share_engram_indices(
                    list(self.engrams.values()),
                    input_ids,
                    document_ids=document_ids,
                )
            except ValueError:
                shared_indices = None

        # Offloaded Engrams can start their CPU->GPU prefetch before the layer
        # stack runs, overlapping the copies with earlier layers' compute.
        prefetched = {}
        for pos, engram in self.engrams.items():
            if engram.is_offloaded and engram.config.auto_prefetch:
                prefetch_ids = (
                    shared_indices
                    if shared_indices is not None
                    else engram.prefetch_indices(input_ids, document_ids=document_ids)
                )
                prefetched[pos] = engram.prefetch_embeddings(prefetch_ids)

        all_attentions = [] if output_attentions else None
        aux_loss = None

        for i, layer in enumerate(self.decoder):
            layer_past = None
            if isinstance(past_key_values, ModelCache):
                if past_key_values[i] is None:
                    past_key_values[i] = build_cache(layer.attn)
                layer_past = past_key_values[i]
            
            # Layer-level checkpointing is handled by the decoder blocks
            # themselves when gradient_checkpointing is enabled.
            out = layer(
                hidden_states=x,
                attention_mask=mask,
                output_attentions=output_attentions,
                position_emb=self.position_emb,
                embedding_start=start_pos,
                past_key_value=layer_past,
            )
            
            x = out.output

            engram = self.engrams[str(i)] if str(i) in self.engrams else None
            if engram is not None:
                x = engram(
                    hidden_states=x,
                    input_ids=None if shared_indices is not None else input_ids,
                    indices=shared_indices,
                    document_ids=document_ids,
                    memory=prefetched.get(str(i)),
                ).hidden_states

            if output_attentions:
                all_attentions.append(out.attention_weights)
            
            if out.aux_loss is not None:
                if aux_loss is None:
                    aux_loss = out.aux_loss
                else:
                    aux_loss += out.aux_loss

        x = self.norm(x)
        if return_last_hidden:
            return CausalLanguageModelOutput(
                logits=None,
                past_key_values=past_key_values,
                aux_loss=aux_loss,
                attentions=all_attentions,
                last_hidden_state=x,
            )
        logits = self.proj_out(x)

        return CausalLanguageModelOutput(
            logits=logits,
            past_key_values=past_key_values,
            aux_loss=aux_loss,
            attentions=all_attentions
        )
