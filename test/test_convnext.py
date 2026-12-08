import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import gc
import shutil

from safetensors.torch import save_file
from transformers import ConvNextConfig, ConvNextModel

from codon import *
from codon.impl import (
    ConvNeXt,
    ConvNeXtBlock,
    ConvNeXtBlockTransition,
    ConvNeXt_Tiny,
    ConvNeXt_Small,
    ConvNeXt_Base,
    ConvNeXt_Large,
    DropPath,
    convnext_sizes,
    remap_convnext_keys,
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


def test_contract():
    section('1. Output contract and shapes (four variants)')
    x = torch.randn(2, 3, 64, 64)
    for variant, size in convnext_sizes.items():
        model = ConvNeXt(variant=variant).eval()
        dim = size['dims'][-1]
        with torch.no_grad():
            feats = model.forward_features(x)

        check(f'{variant}: embed_dim == dims[-1]', model.embed_dim == dim)
        check(f'{variant}: n_blocks == 4 / n_storage_tokens == 0',
              model.n_blocks == 4 and model.n_storage_tokens == 0)
        check(f'{variant}: all dict keys present',
              set(feats) == {'x_norm_clstoken', 'x_storage_tokens', 'x_norm_patchtokens', 'x_prenorm', 'masks'})
        check(f'{variant}: x_norm_clstoken', tuple(feats['x_norm_clstoken'].shape) == (2, dim),
              str(tuple(feats['x_norm_clstoken'].shape)))
        check(f'{variant}: x_storage_tokens is empty', tuple(feats['x_storage_tokens'].shape) == (2, 0, dim),
              str(tuple(feats['x_storage_tokens'].shape)))
        # 64x64 -> stem /4 -> 16x16 -> three transitions /8 -> 2x2 = 4 patches
        check(f'{variant}: x_norm_patchtokens', tuple(feats['x_norm_patchtokens'].shape) == (2, 4, dim),
              str(tuple(feats['x_norm_patchtokens'].shape)))
        check(f'{variant}: x_prenorm and patchtokens have the same shape',
              tuple(feats['x_prenorm'].shape) == (2, 4, dim))
        check(f'{variant}: masks passed through', feats['masks'] is None)

        del model
        gc.collect()


def test_norm_semantics():
    section('2. CLS / patch normalisation semantics (pool->norm, per-token equivalence)')
    model = ConvNeXt_Tiny().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        feats = model.forward_features(x)
        # LayerNorm is per token, so norm(cat([pool, patches])) equals normalising each part separately
        check('x_norm_patchtokens == norm(x_prenorm)',
              close(feats['x_norm_patchtokens'], model.norm(feats['x_prenorm'])),
              maxdiff(feats['x_norm_patchtokens'], model.norm(feats['x_prenorm'])))
        # Recompute CLS by hand: global average pooling of the stage-4 feature map, then normalise
        feat_map = feats['x_prenorm'].permute(0, 2, 1).reshape(2, model.embed_dim, 2, 2)
        cls_manual = model.norm(feat_map.mean([-2, -1]))
        check('x_norm_clstoken == norm(mean(spatial))',
              close(feats['x_norm_clstoken'], cls_manual),
              maxdiff(feats['x_norm_clstoken'], cls_manual))
    del model


def test_training_switch():
    section('3. forward is_training switch')
    model = ConvNeXt_Tiny().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        train_out = model(x, is_training=True)
        eval_out = model(x)
    check('is_training=True returns a dict', isinstance(train_out, dict))
    check('is_training=False returns the CLS tensor', torch.is_tensor(eval_out) and tuple(eval_out.shape) == (2, 768))
    check('head is Identity so both paths agree', close(eval_out, train_out['x_norm_clstoken']))
    del model


def test_intermediate_layers():
    section('4. get_intermediate_layers branches')
    model = ConvNeXt_Tiny().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model.get_intermediate_layers(x, n=1)
        check('n=1: (N, HW, C)', len(out) == 1 and tuple(out[0].shape) == (2, 4, 768),
              str(tuple(out[0].shape)))

        out = model.get_intermediate_layers(x, n=1, return_class_token=True)
        patch, cls_token = out[0]
        check('n=1 + return_class_token: (patch, cls)',
              tuple(patch.shape) == (2, 4, 768) and tuple(cls_token.shape) == (2, 768))

        out = model.get_intermediate_layers(x, n=1, reshape=True)
        check('n=1 + reshape: (N, C, H, W)', tuple(out[0].shape) == (2, 768, 2, 2),
              str(tuple(out[0].shape)))

        out = model.get_intermediate_layers(x, n=1, norm=False)
        check('n=1 + norm=False: (N, HW, C)', tuple(out[0].shape) == (2, 4, 768))

        out = model.get_intermediate_layers(x, n=1, norm=False, reshape=True)
        check('n=1 + norm=False + reshape: (N, C, H, W)', tuple(out[0].shape) == (2, 768, 2, 2),
              str(tuple(out[0].shape)))

        # Earlier layers have larger maps: 16x16(=256) after the stem, halving at every transition -> 64, 16, 4
        out = model.get_intermediate_layers(x, n=[0])
        check('n=[0]: early-layer grid 16x16, channels dims[0]=96', tuple(out[0].shape) == (2, 256, 96),
              str(tuple(out[0].shape)))

        out = model.get_intermediate_layers(x, n=[0, 3])
        check('n=[0, 3]: the two layers have 256 and 4 patches',
              len(out) == 2
              and tuple(out[0].shape) == (2, 256, 96) and tuple(out[1].shape) == (2, 4, 768),
              str([tuple(o.shape) for o in out]))

        out = model.get_intermediate_layers(x, n=4)
        check('n=4: grids are 256/64/16/4 in order',
              [tuple(o.shape) for o in out]
              == [(2, 256, 96), (2, 64, 192), (2, 16, 384), (2, 4, 768)],
              str([tuple(o.shape) for o in out]))

    resized = ConvNeXt_Tiny(patch_size=16).eval()
    with torch.no_grad():
        out = resized.get_intermediate_layers(x, n=1, reshape=True)
    # patch_size=16 -> the feature map is interpolated to (64/16, 64/16) = 4x4
    check('patch_size=16: interpolated to the ViT grid (4, 4)', tuple(out[0].shape) == (2, 768, 4, 4),
          str(tuple(out[0].shape)))
    del model, resized


def test_init_and_backward():
    section('5. Initialisation and backprop')
    model = ConvNeXt_Tiny()
    gammas = [float(b.gamma[0].detach()) for s in model.stages for b in s if b.gamma is not None]
    check('gamma init == layer_scale_init_value',
          len(gammas) == sum(convnext_sizes['tiny']['depths']) and all(abs(g - 1e-6) < 1e-12 for g in gammas))
    check('LayerNorm weight is 1 / bias is 0',
          float(model.norm.weight.mean().detach()) == 1.0
          and float(model.norm.bias.abs().max().detach()) == 0.0)

    model.train()
    feats = model(torch.randn(2, 3, 64, 64), is_training=True)
    feats['x_norm_patchtokens'].sum().backward()
    grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
    check('all parameters received gradients', all(grads), f'{grads.count(False)} / {len(grads)} without gradients')

    # Calling init_weights a second time must not break shapes or normalisation params
    model.init_weights()
    check('LayerNorm still 1 / 0 after calling init_weights again',
          float(model.norm.weight.mean().detach()) == 1.0
          and float(model.norm.bias.abs().max().detach()) == 0.0)
    del model


def test_key_remap():
    section('6. Key mapping (unit)')
    dino = {
        'downsample_layers.0.0.weight': 'stem.conv.weight',
        'downsample_layers.0.1.bias': 'stem.norm.bias',
        'downsample_layers.2.0.weight': 'transitions.1.norm.weight',
        'downsample_layers.2.1.weight': 'transitions.1.conv.weight',
        'downsample_layers.3.1.bias': 'transitions.2.conv.bias',
        'stages.1.2.pwconv1.weight': 'stages.1.2.proj_pw1.weight',
        'stages.1.2.pwconv2.bias': 'stages.1.2.proj_pw2.bias',
        'stages.0.0.dwconv.weight': 'stages.0.0.dwconv.weight',
        'stages.0.0.gamma': 'stages.0.0.gamma',
        'norm.weight': 'norm.weight',
        'backbone.stages.0.1.norm.bias': 'stages.0.1.norm.bias',
        'module.backbone.norm.bias': 'norm.bias',
    }
    got = remap_convnext_keys({k: torch.zeros(1) for k in dino})
    for src, dst in dino.items():
        check(f'DINOv3/timm: {src} -> {dst}', dst in got)

    hf = {
        'convnext.embeddings.patch_embeddings.weight': 'stem.conv.weight',
        'convnext.embeddings.patch_embeddings.bias': 'stem.conv.bias',
        'convnext.embeddings.layernorm.bias': 'stem.norm.bias',
        'convnext.encoder.stages.1.downsampling_layer.0.weight': 'transitions.0.norm.weight',
        'convnext.encoder.stages.1.downsampling_layer.1.weight': 'transitions.0.conv.weight',
        'convnext.encoder.stages.2.layers.3.pwconv1.weight': 'stages.2.3.proj_pw1.weight',
        'convnext.encoder.stages.2.layers.3.layernorm.weight': 'stages.2.3.norm.weight',
        'convnext.encoder.stages.2.layers.3.layer_scale_parameter': 'stages.2.3.gamma',
        'convnext.layernorm.weight': 'norm.weight',
        # Legacy transformers v4 names
        'convnext.convnext.embeddings.convolution.weight': 'stem.conv.weight',
        'convnext.convnext.encoder.stages.1.downsample.0.weight': 'transitions.0.norm.weight',
        'convnext.convnext.encoder.stages.1.downsample.1.bias': 'transitions.0.conv.bias',
    }
    got = remap_convnext_keys({k: torch.zeros(1) for k in hf})
    for src, dst in hf.items():
        check(f'HuggingFace: {src} -> {dst}', dst in got)

    dropped = remap_convnext_keys({'head.weight': torch.zeros(1), 'classifier.bias': torch.zeros(1)})
    check('classification-head keys dropped', dropped == {})

    try:
        remap_convnext_keys({'features.0.0.weight': torch.zeros(1)})
        check('torchvision features.* raises explicitly', False, 'no exception raised')
    except NotImplementedError:
        check('torchvision features.* raises explicitly', True)


def test_parity_with_transformers():
    section('7. Numerical parity with the official transformers implementation')
    variant = 'tiny'
    size = convnext_sizes[variant]
    cfg = ConvNextConfig(
        depths=size['depths'],
        hidden_sizes=size['dims'],
        layer_norm_eps=1e-6,
        layer_scale_init_value=1e-6,
        drop_path_rate=0.0,
    )
    ref = ConvNextModel(cfg).eval()
    model = ConvNeXt(variant=variant).eval()

    # No tempfile here: mkdtemp/TemporaryDirectory create 0o700 directories that this sandbox refuses to write to
    tmp = os.path.join(project_root, '_convnext_tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    try:
        # Go through the real local loading path (safetensors + remap + strict validation)
        safe_path = os.path.join(tmp, 'hf_convnext.safetensors')
        save_file(ref.state_dict(), safe_path)
        model.load_pretrained(safe_path, strict=True)
        check('safetensors: official weights load strictly after key remapping', True)

        # strict validation really works: mismatched weights must raise
        try:
            ConvNeXt(variant='small').load_pretrained(safe_path, strict=True)
            check('strict: raises when the variant mismatches', False, 'no exception raised')
        except RuntimeError:
            check('strict: raises when the variant mismatches', True)

        torch_path = os.path.join(tmp, 'hf_convnext.pth')
        torch.save({'state_dict': ref.state_dict()}, torch_path)
        ConvNeXt(variant=variant).eval().load_pretrained(torch_path, strict=True)
        check('.pth with a state_dict wrapper: loads successfully', True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref_out = ref(x)
        feats = model.forward_features(x)

    n, c, h, w = ref_out.last_hidden_state.shape
    feat_map = feats['x_prenorm'].permute(0, 2, 1).reshape(n, c, h, w)
    check('stage-4 feature map == HF last_hidden_state',
          close(feat_map, ref_out.last_hidden_state),
          maxdiff(feat_map, ref_out.last_hidden_state))
    check('x_norm_clstoken == HF pooler_output (pool->norm semantics match)',
          close(feats['x_norm_clstoken'], ref_out.pooler_output),
          maxdiff(feats['x_norm_clstoken'], ref_out.pooler_output))

    # Confirm once more with a different input size
    x = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        ref_out = ref(x)
        feats = model.forward_features(x)
    n, c, h, w = ref_out.last_hidden_state.shape
    feat_map = feats['x_prenorm'].permute(0, 2, 1).reshape(n, c, h, w)
    check('feature maps match for 96x96 input', close(feat_map, ref_out.last_hidden_state),
          maxdiff(feat_map, ref_out.last_hidden_state))

    del ref, model
    gc.collect()


def test_helpers():
    section('8. Subclasses and DropPath')
    check('ConvNeXt_Tiny variant fixed to tiny', ConvNeXt_Tiny.variant == 'tiny')
    check('all four subclasses map to their variant',
          [ConvNeXt_Tiny.variant, ConvNeXt_Small.variant, ConvNeXt_Base.variant, ConvNeXt_Large.variant]
          == ['tiny', 'small', 'base', 'large'])

    tiny = ConvNeXt_Tiny()
    check('subclass instance variant correct', tiny.variant == 'tiny' and tiny.embed_dim == 768)
    del tiny

    # Explicit depths/dims override the variant table
    custom = ConvNeXt(depths=[1, 1, 1, 1], dims=[16, 32, 64, 128])
    check('explicit depths/dims take effect',
          custom.depths == [1, 1, 1, 1] and custom.embed_dim == 128)
    with torch.no_grad():
        out = custom.forward_features(torch.randn(1, 3, 32, 32))
    check('custom spec forward works', tuple(out['x_norm_patchtokens'].shape) == (1, 1, 128),
          str(tuple(out['x_norm_patchtokens'].shape)))

    # An unknown variant name or a wrong stage count must raise explicitly
    try:
        ConvNeXt(variant='huge')
        check('unknown variant raises', False, 'no exception raised')
    except NotImplementedError:
        check('unknown variant raises', True)
    try:
        ConvNeXt(depths=[1, 1, 1], dims=[16, 32, 64])
        check('non-4-stage model raises', False, 'no exception raised')
    except ValueError:
        check('non-4-stage model raises', True)

    drop = DropPath(0.5)
    drop.train()
    x = torch.ones(1000, 4, 2, 2)
    kept = drop(x)
    check('DropPath zeroes samples in train mode',
          bool((kept == 0).any()) and float(kept.mean()) > 0)
    drop.eval()
    check('DropPath passes through in eval mode', torch.equal(drop(x), x))
    check('drop_prob=0 equals Identity', torch.equal(DropPath(0.0)(x), x))

    check('ConvNeXtBlockTransition in both orders',
          ConvNeXtBlockTransition(4, 8, 4, 4, pre_norm=False).pre_norm is False
          and ConvNeXtBlockTransition(4, 8, 2, 2, pre_norm=True).pre_norm is True)
    stem = ConvNeXtBlockTransition(3, 16, kernel_size=4, stride=4, pre_norm=False)
    with torch.no_grad():
        out = stem(torch.randn(1, 3, 32, 32))
    check('stem shape 32x32 -> 8x8', tuple(out.shape) == (1, 16, 8, 8), str(tuple(out.shape)))
    check('ConvNeXtBlock preserves shape',
          tuple(ConvNeXtBlock(16)(torch.randn(1, 16, 8, 8)).shape) == (1, 16, 8, 8))


def test_serialization():
    section('9. state_dict uniqueness and local save/load roundtrip')
    model = ConvNeXt_Tiny().eval()
    keys = list(model.state_dict().keys())
    # Regression guard: self.norm used to be registered as both norm.* and norms.3.*, making strict loading demand duplicate keys
    check('state_dict has no duplicate norms.* keys', not any(k.startswith('norms.') for k in keys))
    check('the final norm only appears as norm.*', 'norm.weight' in keys and 'norm.bias' in keys)
    check('transition norm/conv keys complete',
          all(k in keys for k in ('transitions.0.norm.weight', 'transitions.0.conv.weight',
                                  'transitions.2.norm.bias', 'transitions.2.conv.bias')))
    check('Layer Scale keys keep the gamma name', 'stages.0.0.gamma' in keys)

    tmp = os.path.join(project_root, '_convnext_tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref_out = model(x)
    try:
        for ext in ('.safetensors', '.pth'):
            path = os.path.join(tmp, f'roundtrip{ext}')
            model.save(path)
            fresh = ConvNeXt_Tiny().eval().load(path, strict=True)
            with torch.no_grad():
                out = fresh(x)
            check(f'codon save/load roundtrip ({ext})', close(out, ref_out), maxdiff(out, ref_out))
            del fresh
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    del model


if __name__ == '__main__':
    test_contract()
    test_norm_semantics()
    test_training_switch()
    test_intermediate_layers()
    test_init_and_backward()
    test_key_remap()
    test_parity_with_transformers()
    test_helpers()
    test_serialization()

    print(f'\n{_CHECKS[0]} checks, {len(_FAILURES)} failed')
    if _FAILURES:
        for name in _FAILURES:
            print(f'  FAILED: {name}')
        sys.exit(1)
    print('ALL PASSED')
