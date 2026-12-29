"""Train TinyAudioCodec with AudioAutoencoderPipeline and resumable Codon checkpoints."""
import sys
from pathlib import Path

START_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(START_DIR.parent))

from start.tiny_audio_codec import TinyAudioCodec, read_pipeline_checkpoint
from research.audio.options import build_parser
from research.audio.runner import run_training


def build_codec(args, encoder_config, decoder_config):
    return TinyAudioCodec(args.model_size, encoder_config=encoder_config,
                          decoder_config=decoder_config, sample_rate=args.sample_rate,
                          upsample=args.upsample, sphere=args.sphere,
                          output_gain=args.output_gain, latent_noise=args.latent_noise)


def parse_args(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(
        output_dir=str(START_DIR / "ckpt" / "tiny_audio_codec"),
        model_size="196m", upsample="hybrid", output_gain=0.05, sphere=True,
        batch_size=1, grad_accum=4, num_workers=0, lr=3e-5, max_steps=50000,
        schedule_steps=50000, log_every=20, sample_every=500, spectral_weight=0.03,
        variance_weight=0.02, latent_noise=0.05, repa_weight=0.01,
        contrast_weight=0.005, recon_only_steps=500, ramp_steps=500,
    )
    args = parser.parse_args(argv)
    out = Path(args.output_dir).expanduser()
    local = out / "last.pt"
    if args.resume is None and local.is_file():
        if args.init_from:
            parser.error("Choose a new --ckpt-dir for --init-from")
        args.resume = str(local)
    if args.resume:
        if args.init_from:
            parser.error("Choose either --resume or --init-from")
        if local.exists() and Path(args.resume).resolve() != local.resolve():
            parser.error("A different last.pt exists. Use a new --ckpt-dir to branch.")
        saved = read_pipeline_checkpoint(args.resume)
        if "optimizers" not in saved["payload"]:
            parser.error("--resume requires a full training checkpoint")
        previous = saved["payload"]["research_args"]
        # Restore model and training choices, leaving run limits, location and logging local.
        keys = ("model_size", "decoder_size", "encoder_config", "decoder_config", "sample_rate",
                "upsample", "sphere", "latent_noise", "output_gain", "teacher_layer",
                "teacher", "tokenizer", "repa_weight", "contrast_weight", "spectral_weight",
                "variance_weight", "recon_only_steps", "ramp_steps", "use_ema", "ema_decay",
                "lr", "warmup_steps", "min_lr_ratio", "schedule_steps", "grad_accum",
                "batch_size", "duration", "recon_loss", "random_crop", "data", "seed")
        defaults = {key: previous[key] for key in keys if key in previous}
        defaults.setdefault("model_size", "42m")
        parser.set_defaults(**defaults, resume=args.resume)
        args = parser.parse_args(argv)
        if args.model_size != defaults["model_size"]:
            parser.error("Cannot resize an existing optimizer checkpoint")
    return args


def main(argv=None):
    return run_training(parse_args(argv), model_factory=build_codec)


if __name__ == "__main__":
    raise SystemExit(main())
