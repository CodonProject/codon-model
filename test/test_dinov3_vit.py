import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import gc
import shutil

from safetensors.torch import save_file
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from codon import *
from codon.impl import (
    DINOv3ViT,
    DINOv3ViTBlock,
    DINOv3ViTRope,
    DINOv3ViT_Small,
    DINOv3ViT_Base,
    DINOv3ViT_Large,
    DINOv3ViT_So400m,
    DINOv3ViT_HugePlus,
    DINOv3ViT_7B,
    ViTDropPath,
    dinov3_sizes,
    remap_dinov3_keys,
)


# Every officially released DINOv3 ViT checkpoint carries 4 register tokens
NUM_REGISTERS = 4
# Local modelscope snapshot (if present, also run the real-weight migration checks)
MODELSCOPE_CKPT = os.path.join(
    os.path.expanduser('~'),
    '.cache', 'modelscope', 'models',
    'facebook--dinov3-vitb16-pretrain-lvd1689m', 'snapshots', 'master',
)

_FAILURES = []
_CHECKS = [0]


def section(title):
    print(f'\n=== {title} ===')


def check(name, condition, detail=''):
    _CHECKS[0] += 1
    if condition:
        print(f'  [ok]   {name}')
    else:
        _FAILURES.append(name)
        print(f'  [FAIL] {name}' + (f'  <- {detail}' if detail else ''))


def close(a, b, atol=1e-5):
    return float((a - b).abs().max()) <= atol


def maxdiff(a, b):
    return f'max|diff|={float((a - b).abs().max()):.3e}'


def tiny_model(**kwargs):
    '''A tiny 4-layer DINOv3ViT for fast contract tests (spec as close as possible to the official ViT-S/16).'''
    kwargs.setdefault('n_storage_tokens', NUM_REGISTERS)
    return DINOv3ViT(
        embed_dim=64,
        depth=4,
        num_heads=4,
        patch_size=16,
        **kwargs,
    )


def test_contract():
    section('1. Output contract and shapes')
    model = tiny_model().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        feats = model.forward_features(x)

    dim = 64
    num_patches = (64 // 16) ** 2  # 4x4
    expected_keys = {
        'x_norm_clstoken', 'x_storage_tokens', 'x_norm_patchtokens',
        'x_norm_alltokens', 'x_prenorm', 'x_prenorm_patchtokens', 'masks',
    }
    check('all keys present', set(feats) == expected_keys, str(sorted(set(feats) ^ expected_keys)))
    check('embed_dim / n_blocks / n_storage_tokens',
          model.embed_dim == dim and model.n_blocks == 4 and model.n_storage_tokens == NUM_REGISTERS)
    check('x_norm_clstoken [N, C]', tuple(feats['x_norm_clstoken'].shape) == (2, dim),
          str(tuple(feats['x_norm_clstoken'].shape)))
    check('x_storage_tokens [N, R, C]', tuple(feats['x_storage_tokens'].shape) == (2, NUM_REGISTERS, dim),
          str(tuple(feats['x_storage_tokens'].shape)))
    check('x_norm_patchtokens [N, HW, C]', tuple(feats['x_norm_patchtokens'].shape) == (2, num_patches, dim),
          str(tuple(feats['x_norm_patchtokens'].shape)))
    check('x_norm_alltokens [N, 1+R+HW, C]',
          tuple(feats['x_norm_alltokens'].shape) == (2, 1 + NUM_REGISTERS + num_patches, dim),
          str(tuple(feats['x_norm_alltokens'].shape)))
    check('x_prenorm and x_norm_alltokens have the same shape (upstream semantics: full sequence)',
          tuple(feats['x_prenorm'].shape) == tuple(feats['x_norm_alltokens'].shape))
    check('x_prenorm_patchtokens and x_norm_patchtokens have the same shape',
          tuple(feats['x_prenorm_patchtokens'].shape) == (2, num_patches, dim))
    check('masks passed through', feats['masks'] is None)

    # With register tokens disabled the storage dim is 0 and everything else is unchanged
    plain = DINOv3ViT(embed_dim=64, depth=4, num_heads=4, patch_size=16).eval()
    with torch.no_grad():
        f2 = plain.forward_features(x)
    check('n_storage_tokens=0: x_storage_tokens is empty [N, 0, C]',
          tuple(f2['x_storage_tokens'].shape) == (2, 0, dim), str(tuple(f2['x_storage_tokens'].shape)))
    check('n_storage_tokens=0: patch count unchanged',
          tuple(f2['x_norm_patchtokens'].shape) == (2, num_patches, dim))
    check('n_storage_tokens=0: sequence is shorter',
          tuple(f2['x_norm_alltokens'].shape) == (2, 1 + num_patches, dim),
          str(tuple(f2['x_norm_alltokens'].shape)))

    # Non-square input
    with torch.no_grad():
        f3 = model.forward_features(torch.randn(1, 3, 96, 64))
    check('non-square input 96x64 -> 6x4=24 patches',
          tuple(f3['x_norm_patchtokens'].shape) == (1, 24, dim),
          str(tuple(f3['x_norm_patchtokens'].shape)))

    del model, plain
    gc.collect()


def test_norm_semantics():
    section('2. Normalisation semantics')
    model = tiny_model().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        feats = model.forward_features(x)
        alltokens = feats['x_norm_alltokens']
        prenorm = feats['x_prenorm']

    check('x_norm_alltokens == norm(x_prenorm)',
          close(alltokens, model.norm(prenorm)), maxdiff(alltokens, model.norm(prenorm)))
    check('x_norm_clstoken == norm(x_prenorm)[:, 0]',
          close(feats['x_norm_clstoken'], model.norm(prenorm)[:, 0]))
    check('x_norm_patchtokens == norm(x_prenorm_patchtokens)',
          close(feats['x_norm_patchtokens'], model.norm(feats['x_prenorm_patchtokens'])))
    check('x_storage_tokens == norm(x_prenorm)[:, 1:1+R]',
          close(feats['x_storage_tokens'], model.norm(prenorm)[:, 1: 1 + NUM_REGISTERS]))

    # CLS / storage tokens plus patch tokens really do rebuild the full sequence
    with torch.no_grad():
        rebuilt = torch.cat([
            feats['x_norm_clstoken'].unsqueeze(1),
            feats['x_storage_tokens'],
            feats['x_norm_patchtokens'],
        ], dim=1)
    check('cls + storage + patch rebuild the full sequence', close(rebuilt, alltokens))
    del model


def test_rope():
    section('3. 2D axial RoPE')
    rope = DINOv3ViTRope(embed_dim=64, num_heads=4, base=100.0, num_prefix_tokens=1 + NUM_REGISTERS)
    check('head_dim = 16', rope.head_dim == 16)
    check('inv_freq length = head_dim/4', tuple(rope.inv_freq.shape) == (4,), str(tuple(rope.inv_freq.shape)))
    check('inv_freq is non-persistent (absent from state_dict)',
          not any('inv_freq' in k for k in DINOv3ViT(embed_dim=64, depth=1, num_heads=4).state_dict()))

    cos, sin = rope.sincos(4, 4, torch.device('cpu'), batch_size=2)
    check('sincos shape [B, 1, P, head_dim]',
          tuple(cos.shape) == (2, 1, 16, 16) and tuple(sin.shape) == (2, 1, 16, 16),
          f'{tuple(cos.shape)} / {tuple(sin.shape)}')
    check('cos^2 + sin^2 == 1', close(cos ** 2 + sin ** 2, torch.ones_like(cos), atol=1e-6))

    # Prefix tokens are not rotated while patch tokens are
    q = torch.randn(2, 4, 1 + NUM_REGISTERS + 16, 16)
    cos1, sin1 = rope.sincos(4, 4, torch.device('cpu'), batch_size=2)
    out = rope(q, cos1, sin1)
    check('prefix tokens are preserved as-is', torch.equal(out[:, :, : 1 + NUM_REGISTERS], q[:, :, : 1 + NUM_REGISTERS]))
    check('patch tokens are rotated', not torch.allclose(out[:, :, 1 + NUM_REGISTERS:], q[:, :, 1 + NUM_REGISTERS:]))

    # Different positions -> different rotations; identical grid -> identical table
    cos2, sin2 = rope.sincos(4, 4, torch.device('cpu'), batch_size=2)
    check('cos/sin reproducible on the same grid', torch.equal(cos1, cos2) and torch.equal(sin1, sin2))
    cos3, _ = rope.sincos(8, 8, torch.device('cpu'), batch_size=2)
    check('cos table differs across grids', cos3.shape[-2] == 64 and not torch.equal(cos1, cos3))

    # Rotation preserves the norm
    rotated = (out[:, :, 1 + NUM_REGISTERS:] ** 2).sum(-1)
    original = (q[:, :, 1 + NUM_REGISTERS:] ** 2).sum(-1)
    check('RoPE preserves the norm', close(rotated, original, atol=1e-4), maxdiff(rotated, original))

    # Coordinate augmentation in train mode changes the table; eval mode does not
    rope_aug = DINOv3ViTRope(
        embed_dim=64, num_heads=4, num_prefix_tokens=1, rescale_coords=2.0,
    )
    rope_aug.eval()
    c_eval, _ = rope_aug.sincos(4, 4, torch.device('cpu'), batch_size=1)
    rope_aug.train()
    c_train, _ = rope_aug.sincos(4, 4, torch.device('cpu'), batch_size=1)
    check('train-mode coordinate augmentation takes effect (eval and train tables differ)', not torch.equal(c_eval, c_train))
    del rope, rope_aug


def test_attention_is_bidirectional():
    section('4. Non-causal (bidirectional) attention')
    torch.manual_seed(0)
    model = tiny_model().eval()
    x = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        feats_full = model.forward_features(x)

    # Replace the bottom-right patch with another value; earlier patch representations must change (they would not under causal attention)
    x2 = x.clone()
    x2[:, :, -16:, -16:] += 3.0
    with torch.no_grad():
        feats2 = model.forward_features(x2)

    first_patch_changed = not torch.allclose(
        feats_full['x_norm_patchtokens'][:, 0], feats2['x_norm_patchtokens'][:, 0], atol=1e-6
    )
    check('changing the last patch affects the first patch (bidirectional attention active)', first_patch_changed)

    with torch.no_grad():
        out = model.forward_features(x, output_attentions=True)
    check('output_attentions returns 4 layers of weights',
          'attentions' in out and len(out['attentions']) == 4)
    attn = out['attentions'][0]
    check('attention weight shape [N, H, L, L]', tuple(attn.shape) == (1, 4, 21, 21), str(tuple(attn.shape)))
    check('attention weights sum to 1 per row', close(attn.sum(-1), torch.ones_like(attn.sum(-1)), atol=1e-5))
    check('attention is non-causal (upper triangle non-zero)', float(attn[..., :10, 10:].abs().max()) > 0.0)
    del model


def test_forward_switch():
    section('5. forward is_training switch and multi-crop input')
    model = tiny_model().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        train_out = model(x, is_training=True)
        eval_out = model(x)
    check('is_training=True returns a dict', isinstance(train_out, dict))
    check('is_training=False returns the CLS tensor [N, C]',
          torch.is_tensor(eval_out) and tuple(eval_out.shape) == (2, 64))
    check('head is Identity so both paths agree', close(eval_out, train_out['x_norm_clstoken']))

    # Multi-crop: list input with different resolutions
    crops = [torch.randn(2, 3, 64, 64), torch.randn(2, 3, 32, 48)]
    with torch.no_grad():
        feats = model.forward_features(crops)
    check('list input returns a list of equal length', isinstance(feats, list) and len(feats) == 2)
    check('crop0 has 16 patches', tuple(feats[0]['x_norm_patchtokens'].shape) == (2, 16, 64),
          str(tuple(feats[0]['x_norm_patchtokens'].shape)))
    check('crop1 has 2x3=6 patches', tuple(feats[1]['x_norm_patchtokens'].shape) == (2, 6, 64),
          str(tuple(feats[1]['x_norm_patchtokens'].shape)))

    try:
        model(crops)
        check('list input + is_training=False raises explicitly', False, 'no exception raised')
    except ValueError:
        check('list input + is_training=False raises explicitly', True)

    # A single image goes through the head
    with torch.no_grad():
        out = model(x)
    check('single image + is_training=False returns [N, C]',
          torch.is_tensor(out) and tuple(out.shape) == (2, 64), str(tuple(out.shape)))
    del model


def test_intermediate_layers():
    section('6. get_intermediate_layers branches')
    model = tiny_model().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model.get_intermediate_layers(x, n=1)
        check('n=1: (N, HW, C)', len(out) == 1 and tuple(out[0].shape) == (2, 16, 64),
              str(tuple(out[0].shape)))

        out = model.get_intermediate_layers(x, n=1, return_class_token=True)
        patch, cls_token = out[0]
        check('n=1 + return_class_token: (patch, cls)',
              tuple(patch.shape) == (2, 16, 64) and tuple(cls_token.shape) == (2, 64))

        out = model.get_intermediate_layers(x, n=1, return_extra_tokens=True)
        patch, extra = out[0]
        check('n=1 + return_extra_tokens: (patch, storage)',
              tuple(patch.shape) == (2, 16, 64) and tuple(extra.shape) == (2, NUM_REGISTERS, 64))

        out = model.get_intermediate_layers(x, n=1, return_class_token=True, return_extra_tokens=True)
        check('n=1 + both flags: 3-tuple', len(out[0]) == 3)

        out = model.get_intermediate_layers(x, n=1, reshape=True)
        check('n=1 + reshape: (N, C, H, W)', tuple(out[0].shape) == (2, 64, 4, 4),
              str(tuple(out[0].shape)))

        out = model.get_intermediate_layers(x, n=1, norm=False)
        check('n=1 + norm=False', tuple(out[0].shape) == (2, 16, 64))

        out = model.get_intermediate_layers(x, n=1, norm=False, reshape=True)
        check('n=1 + norm=False + reshape', tuple(out[0].shape) == (2, 64, 4, 4))

        out = model.get_intermediate_layers(x, n=4)
        check('n=4: four layers', len(out) == 4 and all(tuple(o.shape) == (2, 16, 64) for o in out))

        out = model.get_intermediate_layers(x, n=[0, 3])
        check('n=[0, 3]: explicit layer indices', len(out) == 2 and tuple(out[0].shape) == (2, 16, 64))

        # Different layers must produce different outputs
        out = model.get_intermediate_layers(x, n=[0, 3])
        check('layer 0 and layer 3 outputs differ', not torch.allclose(out[0], out[1]))

    # Intermediate-layer norm semantics
    with torch.no_grad():
        raw = model.get_intermediate_layers(x, n=1, norm=False)[0]
        normed = model.get_intermediate_layers(x, n=1, norm=True)[0]
    check('norm=True == norm(norm=False)', close(normed, model.norm(raw)), maxdiff(normed, model.norm(raw)))
    del model


def test_init_and_backward():
    section('7. Initialisation and backprop')
    model = tiny_model()
    gammas1 = [float(b.gamma1[0].detach()) for b in model.blocks]
    gammas2 = [float(b.gamma2[0].detach()) for b in model.blocks]
    check('gamma1 / gamma2 init == layerscale_init',
          len(gammas1) == 4 and all(abs(g - 1.0) < 1e-12 for g in gammas1 + gammas2))
    check('LayerNorm weight is 1 / bias is 0',
          float(model.norm.weight.mean().detach()) == 1.0
          and float(model.norm.bias.abs().max().detach()) == 0.0)
    check('mask_token initialised to 0', float(model.mask_token.abs().max().detach()) == 0.0)
    check('cls_token / storage_tokens initialised non-zero',
          float(model.cls_token.abs().max().detach()) > 0
          and float(model.storage_tokens.abs().max().detach()) > 0)

    model.train()
    feats = model(torch.randn(2, 3, 64, 64), is_training=True)
    feats['x_norm_patchtokens'].sum().backward()
    # mask_token only participates with masks, so exclude it here
    grads = [p.grad is not None for n, p in model.named_parameters()
             if p.requires_grad and n != 'mask_token']
    check('all parameters except mask_token received gradients', all(grads),
          f'{grads.count(False)} / {len(grads)} without gradients')

    # mask_token only participates with masks, so verify its gradient separately
    model.zero_grad()
    masks = torch.zeros(2, 16, dtype=torch.bool)
    masks[:, :2] = True
    feats = model(torch.randn(2, 3, 64, 64), is_training=True, masks=masks)
    feats['x_norm_patchtokens'].sum().backward()
    check('mask_token has a gradient', model.mask_token.grad is not None
          and float(model.mask_token.grad.abs().max()) > 0)

    model.init_weights()
    check('LayerNorm still 1 / 0 after calling init_weights again',
          float(model.norm.weight.mean().detach()) == 1.0
          and float(model.norm.bias.abs().max().detach()) == 0.0)
    del model


def test_mask_token_path():
    section('8. MAE mask-token path')
    model = tiny_model().eval()
    x = torch.randn(2, 3, 64, 64)
    masks = torch.zeros(2, 16, dtype=torch.bool)
    masks[:, :4] = True
    with torch.no_grad():
        masked = model.forward_features(x, masks=masks)
        plain = model.forward_features(x)
        tokens = model.prepare_tokens_with_masks(x, masks)
        patch_embed_ref = model.prepare_tokens_with_masks(x)

    check('masks passed through', masked['masks'] is masks)
    # After patch embedding the 4 masked positions must all equal mask_token
    mt = model.mask_token[0, 0]
    check('masked positions become mask_token after patch_embed',
          close(tokens[:, 5:9], mt.expand(2, 4, -1), atol=1e-6),
          maxdiff(tokens[:, 5:9], mt.expand(2, 4, -1)))
    check('unmasked positions keep their patch embeddings',
          close(tokens[:, 1 + 4 + 4:], patch_embed_ref[:, 1 + 4 + 4:], atol=1e-6)
          and close(tokens[:, 1:5], patch_embed_ref[:, 1:5], atol=1e-6),
          maxdiff(tokens[:, 1 + 4 + 4:], patch_embed_ref[:, 1 + 4 + 4:]))
    # Note: masked positions share the same input, but RoPE is position-dependent, so layer outputs differ
    check('masked positions differ after RoPE (position-dependent)',
          not torch.allclose(masked['x_prenorm_patchtokens'][:, 0], masked['x_prenorm_patchtokens'][:, 1]))
    del model


def test_key_remap():
    section('9. Key mapping (unit)')
    hf = {
        'embeddings.patch_embeddings.weight': 'patch_embed.weight',
        'embeddings.patch_embeddings.bias': 'patch_embed.bias',
        'embeddings.cls_token': 'cls_token',
        'embeddings.register_tokens': 'storage_tokens',
        'layer.0.attention.q_proj.weight': 'blocks.0.q_proj.weight',
        'layer.0.attention.k_proj.weight': 'blocks.0.k_proj.weight',
        'layer.0.attention.v_proj.bias': 'blocks.0.v_proj.bias',
        'layer.0.attention.o_proj.weight': 'blocks.0.o_proj.weight',
        'layer.3.norm1.weight': 'blocks.3.norm1.weight',
        'layer.3.norm2.bias': 'blocks.3.norm2.bias',
        'layer.11.mlp.up_proj.weight': 'blocks.11.up_proj.weight',
        'layer.11.mlp.down_proj.bias': 'blocks.11.down_proj.bias',
        'layer.11.layer_scale1.lambda1': 'blocks.11.gamma1',
        'layer.11.layer_scale2.lambda1': 'blocks.11.gamma2',
        'norm.weight': 'norm.weight',
        'norm.bias': 'norm.bias',
        # Container prefixes
        'model.embeddings.patch_embeddings.weight': 'patch_embed.weight',
        'backbone.layer.0.norm1.weight': 'blocks.0.norm1.weight',
        'module.model.norm.bias': 'norm.bias',
    }
    got = remap_dinov3_keys({k: torch.zeros(1) for k in hf})
    for src, dst in hf.items():
        check(f'HuggingFace: {src} -> {dst}', dst in got)

    dropped = remap_dinov3_keys({
        'embeddings.mask_token': torch.zeros(1),
        'head.weight': torch.zeros(1),
        'classifier.bias': torch.zeros(1),
        # The RoPE inverse-frequency table is a dynamically rebuilt non-persistent buffer, not a weight
        'rope_embeddings.inv_freq': torch.zeros(1),
        'rope.inv_freq': torch.zeros(1),
    })
    check('mask_token / classification-head / rope-buffer keys dropped', dropped == {}, str(dropped))

    # codon-named input must be idempotent
    codon_named = remap_dinov3_keys({'blocks.0.gamma1': torch.zeros(1), 'norm.weight': torch.zeros(1)})
    check('codon naming idempotent', set(codon_named) == {'blocks.0.gamma1', 'norm.weight'})

    check('dinov3_sizes covers 6 variants', len(dinov3_sizes) == 6, str(sorted(dinov3_sizes)))
    check('vitb16 spec matches config',
          dinov3_sizes['vitb16'] == dict(embed_dim=768, depth=12, num_heads=12, ffn_ratio=4.0))


def test_from_remote_config():
    section('9b. from_remote infers structure and precision from config')
    origin_dir = MODELSCOPE_CKPT
    converted_dir = os.path.join(project_root, 'dinov3-vitb16-fp16')
    if not os.path.exists(os.path.join(origin_dir, 'config.json')):
        print(f'  [skip] {origin_dir}/config.json not found')
        return

    from codon.builtin import repo as repo_mod

    # Replace Repo with a controllable stub that treats the given directory as an already-downloaded cache
    holder = {'dir': origin_dir}

    class _StubRepo:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def download_configured_files(self, platform=None):
            d = holder['dir']
            return [os.path.join(d, 'config.json'), os.path.join(d, 'model.safetensors')]

    original = repo_mod.Repo
    repo_mod.Repo = _StubRepo
    try:
        # ---- A. Meta original weights (fp32, no dtype field) ----
        model = DINOv3ViT_Base.from_remote()
        check('from_remote(original): infers num_register_tokens=4 from config',
              model.n_storage_tokens == NUM_REGISTERS, str(model.n_storage_tokens))
        check('from_remote(original): infers the spec from config',
              model.embed_dim == 768 and model.n_blocks == 12 and model.num_heads == 12)
        check('from_remote(original): reads rope_rescale_coords=2.0 from config',
              model.rope.rescale_coords == 2.0, str(model.rope.rescale_coords))
        check('from_remote(original): reads layer_norm_eps=1e-5 from config', model.norm.eps == 1e-5)
        check('from_remote(original): dtype stays fp32',
              next(model.parameters()).dtype == torch.float32)
        check('from_remote: uses the codon-converted repo',
              DINOv3ViT_Base.__remote_resource__['repo'] == 'CodonProject/DINOv3-ViT-Base',
              DINOv3ViT_Base.__remote_resource__['repo'])
        check('from_remote: keeps the Meta original repo as the source',
              DINOv3ViT_Base.__origin_resource__['repo'] == 'facebook/dinov3-vitb16-pretrain-lvd1689m')
        del model

        # Explicit user arguments take precedence over config
        try:
            DINOv3ViT_Base.from_remote(n_storage_tokens=0)
            check('from_remote: strict raises when an explicit override mismatches the weights', False, 'no exception raised')
        except RuntimeError:
            check('from_remote: strict raises when an explicit override mismatches the weights', True)

        # ---- B. fp16 artifacts produced by the codon conversion ----
        if os.path.exists(os.path.join(converted_dir, 'config.json')):
            holder['dir'] = converted_dir
            model_h = DINOv3ViT_Base.from_remote()
            check('from_remote(codon fp16): dtype=float16 in config -> model is fp16',
                  next(model_h.parameters()).dtype == torch.float16,
                  str(next(model_h.parameters()).dtype))
            check('from_remote(codon fp16): structure still correct',
                  model_h.embed_dim == 768 and model_h.n_storage_tokens == NUM_REGISTERS)
            with torch.no_grad():
                out = model_h(torch.randn(1, 3, 224, 224).half())
            check('from_remote(codon fp16): forward works', tuple(out.shape) == (1, 768) and out.dtype == torch.float16)

            # Explicit fp32 -> weights are upcast back to fp32 for compute
            model_f = DINOv3ViT_Base.from_remote(dtype=torch.float32)
            check('from_remote(dtype=float32): fp16 weights upcast to fp32',
                  next(model_f.parameters()).dtype == torch.float32)
            with torch.no_grad():
                out32 = model_f(torch.randn(1, 3, 224, 224))
            check('from_remote(dtype=float32): forward works and is fp32',
                  out32.dtype == torch.float32)
            del model_h, model_f
        else:
            print(f'  [skip] {converted_dir} not found (run dev/convert_dinov3_fp16.py first)')
    finally:
        repo_mod.Repo = original

    gc.collect()


def test_dtype_handling():
    section('9c. Precision handling (fp16 weights / dtype argument)')
    from codon.impl.dinov3_vit import _parse_config_dtype

    check('_parse_config_dtype recognises float16/fp16/half',
          _parse_config_dtype({'dtype': 'float16'}) == torch.float16
          and _parse_config_dtype({'torch_dtype': 'fp16'}) == torch.float16
          and _parse_config_dtype({'weight_dtype': 'half'}) == torch.float16)
    check('_parse_config_dtype recognises bfloat16', _parse_config_dtype({'dtype': 'bf16'}) == torch.bfloat16)
    check('_parse_config_dtype returns None when the field is absent', _parse_config_dtype({}) is None)

    model = tiny_model()
    tmp = os.path.join(project_root, '_dinov3_tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    half_path = os.path.join(tmp, 'half.safetensors')
    try:
        # Write a set of fp16 weights
        save_file({k: v.half() for k, v in model.state_dict().items()}, half_path)

        # 1) No dtype given: the weights are converted back to the model's current fp32
        m1 = tiny_model().eval()
        m1.load_pretrained(half_path, strict=True)
        check('fp16 weights + fp32 model: automatically upcast to fp32',
              next(m1.parameters()).dtype == torch.float32)

        # 2) dtype=float16 given: precision is checked strictly
        m2 = tiny_model().eval().half()
        m2.load_pretrained(half_path, strict=True, dtype=torch.float16)
        check('fp16 weights + dtype=float16: loads successfully',
              next(m2.parameters()).dtype == torch.float16)

        # 3) dtype is the target precision, not a validation constraint: fp16 weights may upcast to fp32
        m3 = tiny_model().eval()
        m3.load_pretrained(half_path, strict=True, dtype=torch.float32)
        check('fp16 weights + dtype=float32: upcast to fp32 and loaded',
              next(m3.parameters()).dtype == torch.float32)

        # A non-floating target precision must raise instead of silently changing the precision
        try:
            tiny_model().eval().load_pretrained(half_path, strict=True, dtype=torch.int32)
            check('non-floating target precision raises', False, 'no exception raised')
        except RuntimeError:
            check('non-floating target precision raises', True)
        del m3

        # 3) End-to-end fp16 forward works (checks that RoPE cos/sin follow the q/k dtype)
        x32 = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            out_fp32 = m1(x32)
            out_fp16 = m2(x32.half())
        check('fp16 forward output is fp16', out_fp16.dtype == torch.float16)
        diff = float((out_fp16.float() - out_fp32).abs().max())
        check('fp16 forward is close to the fp32 forward (<1e-1)', diff < 1e-1, f'max|diff|={diff:.3e}')

        # Under fp16 the attention intermediates must not be silently promoted to fp32 by RoPE
        with torch.no_grad():
            q = m2.blocks[0].q_proj(m2.blocks[0].norm1(m2.prepare_tokens_with_masks(x32.half())))
        check('projections stay fp16 under fp16', q.dtype == torch.float16)

        del m1, m2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    del model
    gc.collect()


def test_converted_artifacts():
    section('9d. Converted artifact directory (dinov3-vitb16-fp16)')
    out_dir = os.path.join(project_root, 'dinov3-vitb16-fp16')
    weight_path = os.path.join(out_dir, 'model.safetensors')
    if not os.path.exists(weight_path):
        print(f'  [skip] {weight_path} not found (run dev/convert_dinov3_fp16.py first)')
        return

    import json
    from safetensors import safe_open
    from codon.impl.dinov3_vit import _parse_config_dtype

    with open(os.path.join(out_dir, 'config.json'), 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    check('config: key_layout is codon', cfg.get('key_layout') == 'codon')
    check('config: dtype is float16', cfg.get('dtype') == 'float16')
    check('config: points at CodonProject/DINOv3-ViT-Base',
          cfg.get('dinov3_repo') == 'CodonProject/DINOv3-ViT-Base', str(cfg.get('dinov3_repo')))
    check('config: num_register_tokens == 4', cfg.get('num_register_tokens') == NUM_REGISTERS)
    check('config: _parse_config_dtype resolves fp16',
          _parse_config_dtype(cfg) == torch.float16)
    check('preprocessor_config.json exists',
          os.path.exists(os.path.join(out_dir, 'preprocessor_config.json')))
    check('README.md exists and mentions the DINOv3 License',
          os.path.exists(os.path.join(out_dir, 'README.md'))
          and 'dinov3-license' in open(os.path.join(out_dir, 'README.md'), encoding='utf-8').read())

    # Key names and precision
    with safe_open(weight_path, framework='pt') as f:
        keys = list(f.keys())
        dtypes = {f.get_slice(k).get_dtype() for k in keys}
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in keys}
    check('weight keys use the codon layout',
          'blocks.0.q_proj.weight' in keys and 'patch_embed.weight' in keys
          and 'blocks.0.gamma1' in keys and 'storage_tokens' in keys)
    check('no upstream layer.* / lambda1 keys',
          not any(k.startswith('layer.') or 'lambda1' in k for k in keys))
    # mask_token is this implementation's MAE placeholder (absent from the original weights and exported as all zeros);
    # the RoPE inv_freq is a dynamically rebuilt non-persistent buffer and must not be saved
    check('no rope inv_freq (non-persistent buffer)', not any('inv_freq' in k for k in keys))
    check('mask_token placeholder present (all zeros)',
          'mask_token' in keys and shapes['mask_token'] == (1, 1, 768))
    check(f'all weights are F16 ({len(keys)} tensors)', dtypes == {'F16'}, str(dtypes))
    check('depth and dimensions correct',
          shapes['blocks.11.q_proj.weight'] == (768, 768)
          and shapes['blocks.0.up_proj.weight'] == (3072, 768)
          and shapes['storage_tokens'] == (1, NUM_REGISTERS, 768),
          str({k: shapes[k] for k in ('blocks.11.q_proj.weight', 'blocks.0.up_proj.weight', 'storage_tokens')}))

    # Build a model from config, load the artifacts back and compare with the original fp32 weights
    model = DINOv3ViT(
        embed_dim=cfg['hidden_size'],
        depth=cfg['num_hidden_layers'],
        num_heads=cfg['num_attention_heads'],
        ffn_ratio=cfg['intermediate_size'] / cfg['hidden_size'],
        patch_size=cfg['patch_size'],
        n_storage_tokens=cfg['num_register_tokens'],
        norm_eps=cfg['layer_norm_eps'],
        rope_base=cfg['rope_theta'],
        rope_rescale_coords=cfg['pos_embed_rescale'],
        key_bias=cfg['key_bias'],
    ).eval().half()
    model.load_pretrained(weight_path, strict=True, dtype=torch.float16)
    check('model built from config + fp16 artifacts load strictly', True)

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x.half())
    check('fp16 artifacts forward works [N, C]', tuple(out.shape) == (1, 768), str(tuple(out.shape)))
    check('output is fp16', out.dtype == torch.float16)

    # Compare with the original Meta weights (fp32): the fp16 quantisation error must stay reasonable
    if os.path.exists(os.path.join(MODELSCOPE_CKPT, 'model.safetensors')):
        ref_model = DINOv3ViT(
            variant='vitb16', n_storage_tokens=NUM_REGISTERS,
            rope_base=100.0, rope_rescale_coords=2.0,
        ).eval()
        ref_model.load_pretrained(os.path.join(MODELSCOPE_CKPT, 'model.safetensors'), strict=True)
        with torch.no_grad():
            want = ref_model(x)
        diff = float((out.float() - want).abs().max())
        check('fp16 artifacts vs original fp32 weights (max|diff| < 0.5)', diff < 0.5, f'max|diff|={diff:.3e}')
        del ref_model

    del model
    gc.collect()


def test_helpers():
    section('10. Subclasses and helper modules')
    check('DINOv3ViT_Small variant is fixed', DINOv3ViT_Small.variant == 'vits16')
    check('all six subclasses map to their variant',
          [c.variant for c in (DINOv3ViT_Small, DINOv3ViT_Base, DINOv3ViT_Large,
                               DINOv3ViT_So400m, DINOv3ViT_HugePlus, DINOv3ViT_7B)]
          == ['vits16', 'vitb16', 'vitl16', 'vitso400m', 'vith16plus', 'vit7b16'])
    check('subclass variant spec takes effect', DINOv3ViT_Large().embed_dim == 1024 and DINOv3ViT_Large().n_blocks == 24)

    try:
        DINOv3ViT(variant='huge')
        check('unknown variant raises', False, 'no exception raised')
    except NotImplementedError:
        check('unknown variant raises', True)

    drop = ViTDropPath(0.5)
    drop.train()
    x = torch.ones(1000, 8)
    kept = drop(x)
    check('DropPath zeroes samples in train mode', bool((kept == 0).any()) and float(kept.mean()) > 0)
    drop.eval()
    check('DropPath passes through in eval mode', torch.equal(drop(x), x))
    check('drop_prob=0 equals Identity', torch.equal(ViTDropPath(0.0)(x), x))

    # With drop_path_rate>0 each block's rate increases linearly
    dp = DINOv3ViT(embed_dim=32, depth=4, num_heads=2, drop_path_rate=0.4)
    rates = [getattr(b.drop_path1, 'drop_prob', None) for b in dp.blocks]
    check('stochastic depth increases linearly',
          rates[0] is None and abs(rates[-1] - 0.4) < 1e-9
          and [r for r in rates if r is not None] == sorted(r for r in rates if r is not None),
          str(rates))
    check('drop_path is Identity without stochastic depth',
          isinstance(DINOv3ViT(embed_dim=32, depth=2, num_heads=2).blocks[0].drop_path1, nn.Identity))

    block = DINOv3ViTBlock(embed_dim=32, num_heads=4)
    with torch.no_grad():
        out = block(torch.randn(2, 10, 32))
    check('DINOv3ViTBlock preserves shape', tuple(out.shape) == (2, 10, 32), str(tuple(out.shape)))

    check('k_proj has no bias by default', DINOv3ViT(embed_dim=32, depth=1, num_heads=2).blocks[0].k_proj.bias is None)
    check('q/v/o/up/down have bias by default',
          all(getattr(DINOv3ViT(embed_dim=32, depth=1, num_heads=2).blocks[0], n).bias is not None
              for n in ('q_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj')))
    del dp, block


def test_serialization():
    section('11. state_dict uniqueness and local save/load roundtrip')
    model = tiny_model().eval()
    keys = list(model.state_dict().keys())
    check('state_dict has no inv_freq (non-persistent buffer)',
          not any('inv_freq' in k for k in keys))
    check('codon-named keys complete',
          all(k in keys for k in (
              'patch_embed.weight', 'patch_embed.bias', 'cls_token', 'storage_tokens',
              'blocks.0.q_proj.weight', 'blocks.0.k_proj.weight', 'blocks.0.gamma1',
              'blocks.0.gamma2', 'blocks.0.up_proj.weight', 'blocks.0.down_proj.weight',
              'blocks.0.norm1.weight', 'norm.weight', 'norm.bias',
          )), str([k for k in keys][:12]))
    check('no upstream lambda1 naming', not any('lambda1' in k for k in keys))

    tmp = os.path.join(project_root, '_dinov3_tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref_out = model(x)
    try:
        for ext in ('.safetensors', '.pth'):
            path = os.path.join(tmp, f'roundtrip{ext}')
            model.save(path)
            fresh = tiny_model().eval().load(path, strict=True)
            with torch.no_grad():
                out = fresh(x)
            check(f'codon save/load roundtrip ({ext})', close(out, ref_out), maxdiff(out, ref_out))
            del fresh
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    del model


def test_parity_with_transformers():
    section('12. Numerical parity with the official transformers implementation')

    def build_pair(seed=0):
        torch.manual_seed(seed)
        size = dinov3_sizes['vits16']
        cfg = DINOv3ViTConfig(
            hidden_size=size['embed_dim'],
            num_hidden_layers=size['depth'],
            num_attention_heads=size['num_heads'],
            intermediate_size=int(size['embed_dim'] * size['ffn_ratio']),
            layer_norm_eps=1e-5,
            rope_theta=100.0,
            image_size=64,
            patch_size=16,
            num_register_tokens=NUM_REGISTERS,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            layerscale_value=1.0,
            drop_path_rate=0.0,
            pos_embed_rescale=None,
        )
        ref = DINOv3ViTModel(cfg).eval()
        model = DINOv3ViT(
            variant='vits16',
            n_storage_tokens=NUM_REGISTERS,
            rope_base=100.0,
            rope_rescale_coords=None,
        ).eval()
        return ref, model

    ref, model = build_pair()

    tmp = os.path.join(project_root, '_dinov3_tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    try:
        # Go through the real local loading path (safetensors + remap + strict validation)
        safe_path = os.path.join(tmp, 'hf_dinov3.safetensors')
        save_file(ref.state_dict(), safe_path)
        model.load_pretrained(safe_path, strict=True)
        check('safetensors: official weights load strictly after key remapping', True)

        try:
            DINOv3ViT(embed_dim=32, depth=2, num_heads=2, n_storage_tokens=NUM_REGISTERS).load_pretrained(
                safe_path, strict=True
            )
            check('strict: raises when the spec mismatches', False, 'no exception raised')
        except RuntimeError:
            check('strict: raises when the spec mismatches', True)

        # A differing register-token count must also be caught by strict
        try:
            DINOv3ViT(variant='vits16', n_storage_tokens=0).load_pretrained(safe_path, strict=True)
            check('strict: raises when the register-token count mismatches', False, 'no exception raised')
        except RuntimeError:
            check('strict: raises when the register-token count mismatches', True)

        torch_path = os.path.join(tmp, 'hf_dinov3.pth')
        torch.save({'state_dict': ref.state_dict()}, torch_path)
        DINOv3ViT(variant='vits16', n_storage_tokens=NUM_REGISTERS, rope_rescale_coords=None).eval().load_pretrained(
            torch_path, strict=True
        )
        check('.pth with a state_dict wrapper: loads successfully', True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for hw in [(64, 64), (96, 64), (128, 96)]:
        x = torch.randn(2, 3, *hw)
        with torch.no_grad():
            ref_out = ref(x)
            feats = model.forward_features(x)
        check(f'{hw}: full sequence == HF last_hidden_state',
              close(feats['x_norm_alltokens'], ref_out.last_hidden_state),
              maxdiff(feats['x_norm_alltokens'], ref_out.last_hidden_state))
        check(f'{hw}: CLS == HF pooler_output',
              close(feats['x_norm_clstoken'], ref_out.pooler_output),
              maxdiff(feats['x_norm_clstoken'], ref_out.pooler_output))
        check(f'{hw}: patch tokens == HF sequence minus the prefix',
              close(feats['x_norm_patchtokens'], ref_out.last_hidden_state[:, 1 + NUM_REGISTERS:]),
              maxdiff(feats['x_norm_patchtokens'], ref_out.last_hidden_state[:, 1 + NUM_REGISTERS:]))

    # Also compare a configuration without register tokens
    size = dinov3_sizes['vits16']
    cfg0 = DINOv3ViTConfig(
        hidden_size=size['embed_dim'],
        num_hidden_layers=size['depth'],
        num_attention_heads=size['num_heads'],
        intermediate_size=int(size['embed_dim'] * size['ffn_ratio']),
        layer_norm_eps=1e-5,
        image_size=64,
        patch_size=16,
        num_register_tokens=0,
        pos_embed_rescale=None,
    )
    torch.manual_seed(1)
    ref0 = DINOv3ViTModel(cfg0).eval()
    model0 = DINOv3ViT(variant='vits16', n_storage_tokens=0, rope_rescale_coords=None).eval()
    model0.load_state_dict(remap_dinov3_keys(ref0.state_dict()), strict=False)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        check('no register tokens: sequences match',
              close(model0.forward_features(x)['x_norm_alltokens'], ref0(x).last_hidden_state),
              maxdiff(model0.forward_features(x)['x_norm_alltokens'], ref0(x).last_hidden_state))

    del ref, model, ref0, model0
    gc.collect()


def test_real_checkpoint():
    section('13. Real DINOv3 ViT-B/16 weight migration (modelscope snapshot)')
    weight_path = os.path.join(MODELSCOPE_CKPT, 'model.safetensors')
    if not os.path.exists(weight_path):
        print(f'  [skip] {weight_path} not found')
        return

    ref = DINOv3ViTModel.from_pretrained(MODELSCOPE_CKPT, dtype=torch.float32).eval()
    model = DINOv3ViT(
        variant='vitb16',
        n_storage_tokens=NUM_REGISTERS,
        rope_base=100.0,
        rope_rescale_coords=2.0,
    ).eval()
    model.load_pretrained(weight_path, strict=True)
    check('real weights load strictly (renamed to the codon layout)', True)

    keys = list(model.state_dict().keys())
    check('keys use codon naming after loading', 'blocks.0.q_proj.weight' in keys and 'blocks.0.gamma1' in keys)
    check('embed_dim == 768 / 12 layers / 12 heads',
          model.embed_dim == 768 and model.n_blocks == 12 and model.num_heads == 12)

    for hw in [(224, 224), (256, 192)]:
        x = torch.randn(2, 3, *hw)
        with torch.no_grad():
            ref_out = ref(x)
            feats = model.forward_features(x)
        check(f'{hw}: element-wise identical to the official weights',
              close(feats['x_norm_alltokens'], ref_out.last_hidden_state, atol=1e-5),
              maxdiff(feats['x_norm_alltokens'], ref_out.last_hidden_state))
        check(f'{hw}: CLS matches pooler_output',
              close(feats['x_norm_clstoken'], ref_out.pooler_output, atol=1e-5),
              maxdiff(feats['x_norm_clstoken'], ref_out.pooler_output))

    # Intermediate layers: compare with HF output_hidden_states
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        hf_out = ref(x, output_hidden_states=True)
        codon_layers = model.get_intermediate_layers(x, n=[0, 5, 11], norm=False)
    for k, layer_idx in enumerate([0, 5, 11]):
        # HF's hidden_states[0] is the embedding output and [i+1] is layer i's output, both including prefix tokens;
        # this implementation's get_intermediate_layers returns patch tokens only, so align by the prefix length
        want = hf_out.hidden_states[layer_idx + 1][:, 1 + NUM_REGISTERS:]
        check(f'block {layer_idx} patch output matches HF hidden_states',
              close(codon_layers[k], want, atol=1e-5), maxdiff(codon_layers[k], want))

    # Full comparison with prefix and norm: HF's hidden_states are pre-norm, so apply the norm manually
    with torch.no_grad():
        codon_full = model.get_intermediate_layers(x, n=[11], norm=True, return_class_token=True,
                                                   return_extra_tokens=True)[0]
        want_normed = ref.norm(hf_out.hidden_states[12])
    check('patch tokens match after the final norm',
          close(codon_full[0], want_normed[:, 1 + NUM_REGISTERS:], atol=1e-5),
          maxdiff(codon_full[0], want_normed[:, 1 + NUM_REGISTERS:]))
    check('cls token matches after the final norm',
          close(codon_full[1], want_normed[:, 0], atol=1e-5),
          maxdiff(codon_full[1], want_normed[:, 0]))
    check('register tokens match after the final norm',
          close(codon_full[2], want_normed[:, 1: 1 + NUM_REGISTERS], atol=1e-5),
          maxdiff(codon_full[2], want_normed[:, 1: 1 + NUM_REGISTERS]))

    # The reshape branch
    with torch.no_grad():
        reshaped = model.get_intermediate_layers(x, n=1, reshape=True)[0]
    check('reshape: (N, C, 14, 14)', tuple(reshaped.shape) == (1, 768, 14, 14), str(tuple(reshaped.shape)))

    del ref, model
    gc.collect()


if __name__ == '__main__':
    test_contract()
    test_norm_semantics()
    test_rope()
    test_attention_is_bidirectional()
    test_forward_switch()
    test_intermediate_layers()
    test_init_and_backward()
    test_mask_token_path()
    test_key_remap()
    test_helpers()
    test_serialization()
    test_parity_with_transformers()
    test_from_remote_config()
    test_dtype_handling()
    test_converted_artifacts()
    test_real_checkpoint()

    print(f'\n{_CHECKS[0]} checks, {len(_FAILURES)} failed')
    if _FAILURES:
        for name in _FAILURES:
            print(f'  FAILED: {name}')
        sys.exit(1)
    print('ALL PASSED')
