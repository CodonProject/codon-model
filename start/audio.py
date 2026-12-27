'''Train audio models with the ``codon.pipeline.audio`` pipelines.

Examples:
    python start/audio.py --task classification --data D:/Datasets/speech --encoder whisper_tiny
    python start/audio.py --task autoencoder --data D:/Datasets/audio --recon-loss l1
    python start/audio.py --task diffusion --data D:/Datasets/audio --mode latent \
        --diffusion-type flow --repa-weight 0.5 --repa-depth 4
'''
from __future__ import annotations

import argparse
import json
import os
import sys
import wave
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

from codon.data.audio import AudioDataset, AudioToWaveform, WaveformToMel
from codon.pipeline.audio import (
    AudioAutoencoderConfig,
    AudioAutoencoderPipeline,
    AudioClassificationConfig,
    AudioClassificationPipeline,
    AudioDiffusionConfig,
    AudioDiffusionPipeline,
)


START_DIR = Path(__file__).resolve().parent


def json_dict(text: str):
    '''Parse a JSON object argument into a dict.'''
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f'invalid JSON: {error}') from error
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError('expected a JSON object, e.g. {"hidden_size": 256}')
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
    parser.add_argument('--data', required=True, help='audio directory, flat folder, file or manifest')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--steps', type=int, default=None, help='steps per epoch (optional)')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--sample-rate', type=int, default=None)
    parser.add_argument('--duration', type=float, default=None, help='training clip duration in seconds')
    parser.add_argument('--random-crop', action='store_true', help='randomly crop long audio clips')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--warmup-steps', type=int, default=None)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--ckpt-dir', default=str(START_DIR / 'ckpt' / 'audio'))
    parser.add_argument('--save-every', type=int, default=2000, help='save last.pt every N steps')
    parser.add_argument('--keep-last', type=int, default=3)
    parser.add_argument('--resume-from', default=None, help='checkpoint path to resume from')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--use-ema', type=bool_flag, default=True)
    parser.add_argument('--eval-every', type=int, default=None)

    # Classification options.
    parser.add_argument('--encoder', default='whisper_tiny')
    parser.add_argument('--encoder-kwargs', type=json_dict, default={})
    parser.add_argument('--num-classes', type=int, default=None)
    parser.add_argument('--feature-dim', type=int, default=None)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--classifier-head', default='linear', choices=('linear', 'cosine', 'aam'))
    parser.add_argument('--aam-margin', type=float, default=0.2)
    parser.add_argument('--aam-scale', type=float, default=30.0)
    parser.add_argument('--pretrained', action='store_true')
    parser.add_argument('--num-mel-bins', type=int, default=80)
    parser.add_argument('--max-frames', type=int, default=3000)
    parser.add_argument('--n-fft', type=int, default=400)
    parser.add_argument('--hop-length', type=int, default=160)

    # Autoencoder options.
    parser.add_argument('--autoencoder-type', default='dac')
    parser.add_argument('--model-kwargs', type=json_dict, default={})
    parser.add_argument('--autoencoder-kwargs', type=json_dict, default={})
    parser.add_argument('--recon-loss', default='l1', choices=('l1', 'l2', 'mse'))
    parser.add_argument('--recon-weight', type=float, default=1.0)
    parser.add_argument('--quant-weight', type=float, default=1.0)

    # Diffusion options.
    parser.add_argument('--mode', default='latent', choices=('latent', 'waveform'))
    parser.add_argument('--diffusion-type', default='ddpm', choices=('ddpm', 'flow'))
    parser.add_argument('--patch-size', type=int, default=2)
    parser.add_argument('--class-dropout-prob', type=float, default=0.1)
    parser.add_argument('--dit-kwargs', type=json_dict, default={})
    parser.add_argument('--num-train-timesteps', type=int, default=1000)
    parser.add_argument('--beta-schedule', default='linear', choices=('linear', 'scaled_linear', 'cosine'))
    parser.add_argument('--time-scale', type=float, default=None)
    parser.add_argument('--repa-weight', type=float, default=0.0)
    parser.add_argument('--repa-depth', type=int, default=4)
    parser.add_argument('--repa-encoder', default='whisper_tiny')
    parser.add_argument('--repa-pretrained', action='store_true')
    parser.add_argument('--repa-encoder-kwargs', type=json_dict, default={})
    parser.add_argument('--repa-projector-dim', type=int, default=2048)
    parser.add_argument('--repa-num-mel-bins', type=int, default=80)
    parser.add_argument('--latent-scaling-factor', type=float, default=None)
    parser.add_argument('--eval-guidance-scale', type=float, default=2.0)
    parser.add_argument('--eval-num-steps', type=int, default=50)
    parser.add_argument('--eval-num-samples', type=int, default=4)
    parser.add_argument('--sample-out', default=None, help='optional .wav output path for generated samples')
    return parser.parse_args()


def _save_wav(path: str, waveform, sample_rate: int) -> None:
    import torch
    tensor = waveform.detach().float().cpu().reshape(-1).clamp(-1.0, 1.0)
    pcm = (tensor * 32767.0).round().to(torch.int16).numpy().tobytes()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm)


def main() -> None:
    args = parse_args()
    sample_rate = args.sample_rate
    duration = args.duration
    if sample_rate is None:
        if args.task == 'classification' or (args.task == 'diffusion' and args.mode == 'waveform'):
            sample_rate = 16000
        elif args.task == 'autoencoder' and args.autoencoder_type.lower() in (
            'causal_audio_vae', 'causal-audio-vae'
        ):
            sample_rate = 16000
        else:
            sample_rate = 44100
    if duration is None:
        duration = 30.0 if args.task == 'classification' else 1.0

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
        eval_every_epochs=args.eval_every,
        sample_rate=int(sample_rate),
        duration=float(duration),
        num_workers=int(args.num_workers),
        batch_size=int(args.batch_size),
    )

    sample_out_pipeline = None
    if args.task == 'classification':
        config = AudioClassificationConfig(
            **base_fields,
            encoder=args.encoder,
            encoder_kwargs=args.encoder_kwargs,
            num_classes=args.num_classes,
            feature_dim=args.feature_dim,
            dropout=float(args.dropout),
            classifier_head=args.classifier_head,
            aam_margin=float(args.aam_margin),
            aam_scale=float(args.aam_scale),
            pretrained=bool(args.pretrained),
            num_mel_bins=int(args.num_mel_bins),
            max_frames=int(args.max_frames),
            n_fft=int(args.n_fft),
            hop_length=int(args.hop_length),
        )
        transforms = [
            AudioToWaveform(
                sample_rate=int(sample_rate),
                duration=float(duration),
            ),
            WaveformToMel(
                num_mel_bins=int(args.num_mel_bins),
                sample_rate=int(sample_rate),
                n_fft=int(args.n_fft),
                hop_length=int(args.hop_length),
                max_frames=int(args.max_frames),
            ),
        ]
        dataset = AudioDataset(args.data, transforms=transforms, sample_rate=int(sample_rate))
        if config.num_classes is None:
            classes = getattr(dataset, 'classes', None)
            config.num_classes = len(classes) if classes else 1
        pipeline = AudioClassificationPipeline(config)
    elif args.task == 'autoencoder':
        model_kwargs = dict(args.autoencoder_kwargs)
        model_kwargs.update(args.model_kwargs)
        config = AudioAutoencoderConfig(
            **base_fields,
            autoencoder_type=args.autoencoder_type,
            model_kwargs=model_kwargs,
            recon_loss=args.recon_loss,
            recon_weight=float(args.recon_weight),
            quant_weight=float(args.quant_weight),
        )
        dataset = AudioDataset(
            args.data,
            sample_rate=int(sample_rate),
            transforms=AudioToWaveform(
                sample_rate=int(sample_rate),
                duration=float(duration),
                random_crop=bool(args.random_crop),
            ),
        )
        pipeline = AudioAutoencoderPipeline(config)
    else:
        config_dict = dict(
            **base_fields,
            mode=args.mode,
            diffusion_type=args.diffusion_type,
            patch_size=int(args.patch_size),
            num_classes=args.num_classes,
            class_dropout_prob=float(args.class_dropout_prob),
            autoencoder_type=args.autoencoder_type,
            autoencoder_kwargs=args.autoencoder_kwargs,
            dit_kwargs=args.dit_kwargs,
            num_train_timesteps=int(args.num_train_timesteps),
            beta_schedule=args.beta_schedule,
            time_scale=args.time_scale,
            repa_weight=float(args.repa_weight),
            repa_depth=int(args.repa_depth),
            repa_encoder=args.repa_encoder,
            repa_pretrained=bool(args.repa_pretrained),
            repa_encoder_kwargs=args.repa_encoder_kwargs,
            repa_projector_dim=int(args.repa_projector_dim),
            repa_num_mel_bins=int(args.repa_num_mel_bins),
            latent_scaling_factor=args.latent_scaling_factor,
            eval_guidance_scale=float(args.eval_guidance_scale),
            eval_num_steps=int(args.eval_num_steps),
            eval_num_samples=int(args.eval_num_samples),
        )
        config = AudioDiffusionConfig(**config_dict)
        dataset = AudioDataset(
            args.data,
            sample_rate=int(sample_rate),
            transforms=AudioToWaveform(
                sample_rate=int(sample_rate),
                duration=float(duration),
                random_crop=bool(args.random_crop),
            ),
        )
        if config.num_classes is None:
            classes = getattr(dataset, 'classes', None)
            if classes:
                config.num_classes = len(classes)
        pipeline = AudioDiffusionPipeline(config)
        if args.sample_out:
            sample_out_pipeline = pipeline

    metrics = pipeline.train(
        dataset,
        num_epochs=args.epochs,
        steps_per_epoch=args.steps,
        use_amp=bool(args.use_amp),
        resume_from=args.resume_from,
    )
    print(f'finished task={args.task}: {metrics}')

    if sample_out_pipeline is not None and args.sample_out:
        waveforms = sample_out_pipeline.sample(int(args.eval_num_samples))
        for index in range(waveforms.shape[0]):
            target = args.sample_out
            if waveforms.shape[0] > 1:
                base = Path(target)
                target = str(base.with_name(f'{base.stem}_{index}{base.suffix}'))
            _save_wav(target, waveforms[index], int(sample_rate))
        print(f'saved {waveforms.shape[0]} sample(s) to {args.sample_out}')


if __name__ == '__main__':
    main()
