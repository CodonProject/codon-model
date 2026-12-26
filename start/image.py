'''Train image models with the ``codon.pipeline.image`` pipelines.

Examples:
    python start/image.py --task classification --data D:/Datasets/flowers --backbone resnet
    python start/image.py --task autoencoder --data D:/Datasets/images --recon-loss l1
    python start/image.py --task diffusion --data D:/Datasets/images --mode pixel --diffusion-type flow
    python start/image.py --task diffusion --data D:/Datasets/images --mode latent \
        --autoencoder-kwargs '{"patch_size": 8, "latent_dim": 64}'
'''
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Windows: torch inductor reads Jinja templates with the locale codec, which
# fails under GBK. Re-run this script in UTF-8 mode before importing torch.
if (__name__ == '__main__' and os.name == 'nt'
        and not sys.flags.utf8_mode
        and os.environ.get('_CODON_UTF8_REEXEC') != '1'):
    os.environ['_CODON_UTF8_REEXEC'] = '1'
    os.environ['PYTHONUTF8'] = '1'
    try:
        os.execv(sys.executable, [sys.executable, '-X', 'utf8', *sys.argv])
    except OSError:
        pass

# Allow running this file directly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codon.data.image import ImageDataset
from codon.pipeline.image import (
    ImageAutoencoderConfig,
    ImageAutoencoderPipeline,
    ImageClassificationConfig,
    ImageClassificationPipeline,
    ImageDiffusionConfig,
    ImageDiffusionPipeline,
    ImageToTensor,
)


START_DIR = Path(__file__).resolve().parent


def json_dict(text: str):
    '''Parse a JSON object argument into a dict.'''
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f'invalid JSON: {error}') from error
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError('expected a JSON object, e.g. {"patch_size": 8}')
    return value


def bool_flag(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ('1', 'true', 'yes', 'on'):
        return True
    if lowered in ('0', 'false', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'expected true/false, got {value!r}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--task', required=True, choices=('classification', 'autoencoder', 'diffusion'))
    parser.add_argument('--data', required=True, help='image directory, flat folder or manifest')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--steps', type=int, default=None, help='steps per epoch (optional)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--warmup-steps', type=int, default=None)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--ckpt-dir', default=str(START_DIR / 'ckpt' / 'image'))
    parser.add_argument('--save-every', type=int, default=2000, help='save last.pt every N steps')
    parser.add_argument('--keep-last', type=int, default=3)
    parser.add_argument('--resume-from', default=None, help='checkpoint path to resume from')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--use-ema', type=bool_flag, default=True)

    # Classification options.
    parser.add_argument('--backbone', default='resnet',
                        choices=('resnet', 'convnext', 'mobilenetv3', 'dinov3'))
    parser.add_argument('--num-classes', type=int, default=None)
    parser.add_argument('--backbone-kwargs', type=json_dict, default={})
    parser.add_argument('--feature-dim', type=int, default=None)
    parser.add_argument('--dropout', type=float, default=0.0)

    # Autoencoder options.
    parser.add_argument('--autoencoder-type', default='motif_v1')
    parser.add_argument('--model-kwargs', type=json_dict, default={})
    parser.add_argument('--autoencoder-kwargs', type=json_dict, default={})
    parser.add_argument('--recon-loss', default='l1', choices=('l1', 'l2', 'mse'))
    parser.add_argument('--recon-weight', type=float, default=1.0)
    parser.add_argument('--quant-weight', type=float, default=1.0)
    parser.add_argument('--perceptual-weight', type=float, default=0.0)
    parser.add_argument('--adv-weight', type=float, default=0.1)

    # Diffusion options.
    parser.add_argument('--mode', default='pixel', choices=('pixel', 'latent'))
    parser.add_argument('--diffusion-type', default='ddpm', choices=('ddpm', 'flow'))
    parser.add_argument('--in-channels', type=int, default=3)
    parser.add_argument('--patch-size', type=int, default=None)
    parser.add_argument('--class-dropout-prob', type=float, default=0.1)
    parser.add_argument('--dit-kwargs', type=json_dict, default={})
    parser.add_argument('--time-scale', type=float, default=None)
    parser.add_argument('--repa-weight', type=float, default=0.0)
    parser.add_argument('--repa-depth', type=int, default=8)
    parser.add_argument('--repa-encoder-kwargs', type=json_dict, default={})
    parser.add_argument('--repa-projector-dim', type=int, default=2048)
    parser.add_argument('--eval-guidance-scale', type=float, default=2.0)
    parser.add_argument('--eval-num-steps', type=int, default=50)
    parser.add_argument('--eval-num-samples', type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_fields = dict(
        compiled=bool(args.compile),
        learning_rate=float(args.lr),
        weight_decay=float(args.weight_decay),
        grad_accum_steps=int(args.grad_accum),
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        grad_clip_norm=float(args.grad_clip),
        device=args.device,
        seed=args.seed,
        ckpt_dir=args.ckpt_dir,
        save_every_steps=int(args.save_every),
        keep_last=int(args.keep_last),
        use_progress=not args.no_progress,
        use_ema=bool(args.use_ema),
        image_size=int(args.image_size),
        num_workers=int(args.num_workers),
        batch_size=int(args.batch_size),
    )

    if args.task == 'classification':
        config = ImageClassificationConfig(
            **base_fields,
            value_range='-11',
            backbone=args.backbone,
            num_classes=args.num_classes,
            backbone_kwargs=args.backbone_kwargs,
            feature_dim=args.feature_dim,
            dropout=float(args.dropout),
        )
        dataset = ImageDataset(
            args.data,
            transforms=ImageToTensor(image_size=args.image_size, value_range='-11'),
        )
        if config.num_classes is None:
            classes = getattr(dataset, 'classes', None)
            config.num_classes = len(classes) if classes else 1
        pipeline = ImageClassificationPipeline(config)
    elif args.task == 'autoencoder':
        model_kwargs = dict(args.autoencoder_kwargs)
        model_kwargs.update(args.model_kwargs)
        config = ImageAutoencoderConfig(
            **base_fields,
            value_range='01',
            autoencoder_type=args.autoencoder_type,
            model_kwargs=model_kwargs,
            recon_loss=args.recon_loss,
            recon_weight=float(args.recon_weight),
            quant_weight=float(args.quant_weight),
            perceptual_weight=float(args.perceptual_weight),
            adv_weight=float(args.adv_weight),
        )
        dataset = ImageDataset(
            args.data,
            transforms=ImageToTensor(image_size=args.image_size, value_range='01'),
        )
        pipeline = ImageAutoencoderPipeline(config)
    else:
        config_dict = dict(
            **base_fields,
            value_range='-11',
            mode=args.mode,
            in_channels=int(args.in_channels),
            diffusion_type=args.diffusion_type,
            num_classes=args.num_classes,
            class_dropout_prob=float(args.class_dropout_prob),
            autoencoder_type=args.autoencoder_type,
            autoencoder_kwargs=args.autoencoder_kwargs,
            dit_kwargs=args.dit_kwargs,
            time_scale=args.time_scale,
            repa_weight=float(args.repa_weight),
            repa_depth=int(args.repa_depth),
            repa_encoder_kwargs=args.repa_encoder_kwargs,
            repa_projector_dim=int(args.repa_projector_dim),
            eval_guidance_scale=float(args.eval_guidance_scale),
            eval_num_steps=int(args.eval_num_steps),
            eval_num_samples=int(args.eval_num_samples),
        )
        if args.patch_size is not None:
            config_dict['patch_size'] = int(args.patch_size)
        config = ImageDiffusionConfig(**config_dict)
        dataset = ImageDataset(
            args.data,
            transforms=ImageToTensor(image_size=args.image_size, value_range='-11'),
        )
        if config.num_classes is None:
            classes = getattr(dataset, 'classes', None)
            if classes:
                config.num_classes = len(classes)
        pipeline = ImageDiffusionPipeline(config)

    metrics = pipeline.train(
        dataset,
        num_epochs=args.epochs,
        steps_per_epoch=args.steps,
        use_amp=bool(args.use_amp),
        resume_from=args.resume_from,
    )
    print(f'finished task={args.task}: {metrics}')


if __name__ == '__main__':
    main()
