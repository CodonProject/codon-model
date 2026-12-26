'''Build a small decoder-only language model (~50M parameters with Engram).'''
import re
import sys
from pathlib import Path

# Allow running this file directly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codon import *

from codon.block import (
    DecoderLayerConfig,
    Engram,
    EngramConfig,
    RotaryEmbedding,
    build_decoder_stack,
)
from codon.model.types.language import CausalLanguageModel, CausalLanguageModelOutput


def checkpoint_uses_legacy_qkv(path) -> bool:
    '''Return True when a checkpoint still stores separate q/k/v attention weights.'''
    obj = torch.load(str(path), map_location='cpu', weights_only=False)
    if isinstance(obj, dict) and '__pipeline__' in obj:
        payload = obj.get('payload')
        obj = payload.get('model') if isinstance(payload, dict) else None
    elif isinstance(obj, dict):
        for key in ('model', 'model_state_dict', 'state_dict'):
            if isinstance(obj.get(key), dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        return False
    has_legacy = any(key.endswith(('attn.q_proj.weight', 'attn.q_proj.bias'))
                     for key in obj)
    has_fused = any('attn.qkv_proj.' in key for key in obj)
    return has_legacy and not has_fused


def _remap_engram_layers(state_dict, model):
    '''Move a single Engram module from an old Stack index to the model's index.'''
    state = dict(state_dict)
    new_indices = [
        index for index, layer in enumerate(model.decoder.layers)
        if isinstance(layer, Engram)
    ]
    if len(new_indices) != 1:
        return state
    pattern = re.compile(r'^decoder\.layers\.(\d+)\.tables$')
    old_indices = sorted({
        int(match.group(1)) for key in state
        if (match := pattern.match(key)) is not None
    })
    if len(old_indices) != 1 or old_indices[0] == new_indices[0]:
        return state
    old_index, new_index = old_indices[0], new_indices[0]
    total = len(model.decoder.layers)
    if old_index >= total or new_index >= total:
        return state

    def semantics(engram_index):
        order, decoder_index = [], 0
        for index in range(total):
            if index == engram_index:
                order.append(('engram',))
            else:
                order.append(('decoder', decoder_index))
                decoder_index += 1
        return order

    old_order, new_order = semantics(old_index), semantics(new_index)
    mapping = {
        old: new_order.index(old_semantics)
        for old, old_semantics in enumerate(old_order)
    }
    remapped = {}
    layer_pattern = re.compile(r'^decoder\.layers\.(\d+)\.(.*)$')
    for key, value in state.items():
        match = layer_pattern.match(key)
        if match is not None:
            old = int(match.group(1))
            if old in mapping:
                key = f'decoder.layers.{mapping[old]}.{match.group(2)}'
        remapped[key] = value
    return remapped


def _fuse_legacy_qkv(state_dict):
    '''Concatenate legacy q/k/v projections into a fused qkv_proj state dict.'''
    state = dict(state_dict)
    for part in ('weight', 'bias'):
        pattern = re.compile(rf'^(.*\.attn\.)q_proj\.{part}$')
        prefixes = sorted({
            match.group(1) for key in state
            if (match := pattern.match(key)) is not None
        })
        for prefix in prefixes:
            q = state[f'{prefix}q_proj.{part}']
            k = state.get(f'{prefix}k_proj.{part}')
            v = state.get(f'{prefix}v_proj.{part}')
            if k is None or v is None:
                continue
            target = f'{prefix}qkv_proj.{part}'
            if target not in state:
                state[target] = torch.cat([q, k, v], dim=0)
            del state[f'{prefix}q_proj.{part}']
            del state[f'{prefix}k_proj.{part}']
            del state[f'{prefix}v_proj.{part}']
    return state


class ChipLM(CausalLanguageModel):
    '''Decoder-only LM with tied embeddings.'''

    def __init__(
        self,
        # 16064 keeps the tied-embedding total at 42,429,312 (~42.43M), which
        # is divisible by 128 while vocab_size itself is divisible by 64.
        vocab_size: int = 16064,
        model_dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 8,
        num_kv_heads: int = 4,
        hidden_dim: int = 1408,
        dropout: float = 0.0,
        # Engram geometry: 16 hash tables (orders 2/3 x 8 heads) x 64 dims.
        # table_size=5851 (prime) brings the full model to 49,998,977 params,
        # i.e. 50.00M rounded, while staying just under the 50M budget.
        engram_layers: tuple = (0,),
        engram_ngram_orders: tuple = (2, 3),
        engram_num_heads: int = 8,
        engram_head_dim: int = 64,
        engram_table_size: int = 5851,
        fuse_qkv: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_emb = nn.Embedding(vocab_size, model_dim)
        self.engram_layers = tuple(engram_layers)
        self.fuse_qkv = bool(fuse_qkv)
        # ChipLM previously passed no position_emb to the decoder, so attention
        # ran without RoPE.  Keep a non-parameter rotary module on the model and
        # feed it through the stack so RoPE (and the fused QK-Norm+RoPE kernel)
        # actually applies.  8192 positions cover the 512..2048 contexts used
        # here without allocating the default 131072-entry tables.
        self.position_emb = RotaryEmbedding(model_dim // num_heads, max_len=8192)

        layer_config = DecoderLayerConfig(
            model_dim=model_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            dropout=dropout,
            attn='mha',
            attn_kwargs={'fuse_qkv': self.fuse_qkv},
            ffn='swiglu',
            ffn_kwargs={'hidden_features': hidden_dim, 'dropout': 0.0},
        )
        engram_config = EngramConfig(
            vocab_size=vocab_size,
            hidden_size=model_dim,
            ngram_orders=engram_ngram_orders,
            num_heads=engram_num_heads,
            head_dim=engram_head_dim,
            table_size=engram_table_size,
        )
        self.decoder = build_decoder_stack(
            layer_config,
            num_layers=num_layers,
            engram_config=engram_config,
            engram_layers=self.engram_layers,
        )
        self.lm_head = nn.Linear(model_dim, vocab_size, bias=False)
        self.tie_weights('token_emb', 'lm_head').init_weights()

    def load_state_dict(self, state_dict, *args, **kwargs):
        state_dict = _remap_engram_layers(state_dict, self)
        if self.fuse_qkv:
            state_dict = _fuse_legacy_qkv(state_dict)
        return super().load_state_dict(state_dict, *args, **kwargs)

    @property
    def proj_out(self) -> nn.Linear:
        '''Expose the LM head as ``proj_out`` so pipelines can use fused linear CE.

        A property (not an ``nn.Module`` attribute) keeps the state-dict keys
        unchanged: the weight is still stored only as ``lm_head.weight``.
        '''
        return self.lm_head

    def forward(
        self,
        input_ids,
        attention_mask=None,
        start_pos=0,
        past_key_values=None,
        document_ids=None,
        output_attentions=False,
        return_last_hidden: bool = False,
        **kwargs,
    ):
        x = self.token_emb(input_ids)
        out = self.decoder(
            x,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            embedding_start=start_pos,
            position_emb=self.position_emb,
            past_key_values=past_key_values,
            input_ids=input_ids,
            document_ids=document_ids,
        )
        if return_last_hidden:
            return CausalLanguageModelOutput(
                logits=None,
                past_key_values=out.past_key_values,
                aux_loss=out.aux_loss,
                last_hidden_state=out.output,
            )
        return CausalLanguageModelOutput(
            logits=self.lm_head(out.output),
            past_key_values=out.past_key_values,
            aux_loss=out.aux_loss,
        )


if __name__ == '__main__':
    torch.manual_seed(0)
    model = ChipLM()
    total = model.count_params()
    print(f'parameters: {total:,} ({model.count_params(human_readable=True)})')
    assert total < 50_000_000, f'expected total under 50M, got {total:,}'
    assert f'{total / 1e6:.2f}' == '50.00', f'expected 50.00M rounded, got {total:,}'
    assert model.vocab_size % 64 == 0, f'expected vocab_size divisible by 64, got {model.vocab_size}'

    input_ids = torch.randint(0, model.vocab_size, (2, 16))
    with torch.no_grad():
        logits = model(input_ids).logits
    print(f'logits: {tuple(logits.shape)}')
    assert logits.shape == (2, 16, model.vocab_size)

    for name, module in model.named_modules():
        if isinstance(module, Engram):
            print(f'engram: {name}')
            print(f'  {module}')
            print(f'  active_params: {module.active_parameter_count:,}')
