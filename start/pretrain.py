'''Pretrain ChipLM with ``PretrainPipeline`` at a 2048-token context.

Data comes from the TinyCorpus parquet shards (``uid / content / lang / source``)
by default. ``TextFileDataset`` tokenizes ``content`` on demand with
``start/tokenizer.ctok`` and returns whole-document token ids
(``segment=False``); the pipeline's ``ChunkedTokenStream`` adds one EOS per
document and packs documents across boundaries into ``(input_ids, labels)``
chunks, so long documents do not get an artificial EOS every ``--context``
tokens and no tokenized dataset is written to disk.
TinyCorpus is detected automatically and its text is cleaned on read (HTML
entities, English detokenisation, CJK spacing and dashes), so no rows need to
be excluded. An optional repeatable ``--exclude FIELD=VALUE`` is still
available for custom datasets.
The backbone is optimized by one ``JointOptimizer`` holding Muon (2-D/4-D
weights) and AdamW (embeddings, norms, 1-D params) with a shared scheduler.

Examples:
    python start/pretrain.py --steps 100
    python start/pretrain.py --data D:/Datasets/TinyCorpus --batch-tokens 4096 --steps 1000
    python start/pretrain.py --data D:/Datasets/custom.parquet --exclude source=books
    python start/pretrain.py --context 2048 --ckpt-dir start/ckpt/chiplm-2048 --compile
'''
from __future__ import annotations

import argparse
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

import torch

from codon.data.text import TextFileDataset
from codon.pipeline.pretrain import PretrainConfig, PretrainPipeline
from codon.utils.tokens import PackedTokenizer
from start.build_decoder import ChipLM, checkpoint_uses_legacy_qkv


START_DIR = Path(__file__).resolve().parent


def exclude_pair(text: str) -> tuple[str, str]:
    '''Parse a repeatable ``--exclude FIELD=VALUE`` pair.'''
    if '=' not in text:
        raise argparse.ArgumentTypeError(f'expected FIELD=VALUE, got {text!r}')
    field, value = text.split('=', 1)
    if not field:
        raise argparse.ArgumentTypeError(f'empty field name in {text!r}')
    return field, value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default='D:/Datasets/TinyCorpus',
                        help='parquet file, directory of parquet shards, or directory of .txt files')
    parser.add_argument('--exclude', action='append', default=[], type=exclude_pair,
                        metavar='FIELD=VALUE',
                        help='exclude parquet rows whose FIELD equals VALUE '
                             '(repeatable; optional, no default exclusion)')
    parser.add_argument('--tokenizer', default=str(START_DIR / 'tokenizer.ctok'),
                        help='PackedTokenizer .ctok archive')
    parser.add_argument('--context', type=int, default=2048,
                        help='training context length (target_context); default 2048')
    parser.add_argument('--batch-tokens', type=int, default=2048,
                        help='tokens per optimizer step (global_batch_tokens); default 2048. '
                             'At context 2048, 8192 tokens (~4.9 GB peak) is about 1.5x '
                             'faster than 2048 on an 8 GB GPU; 16384 exceeds 8 GB.')
    parser.add_argument('--epochs', type=int, default=1, help='number of epochs')
    parser.add_argument('--steps', type=int, default=None,
                        help='stop after N optimization steps per epoch (default: full plan)')
    parser.add_argument('--step-mode', default='overfit',
                        choices=('min', 'recommended', 'overfit'),
                        help='training budget strategy: min=20, recommended=80, '
                             'overfit=200 tokens per active parameter '
                             '(default: overfit)')
    parser.add_argument('--lr', type=float, default=3e-4, help='peak learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.1)
    parser.add_argument('--grad-accum', type=int, default=1,
                        help='gradient accumulation micro-batches per optimizer step')
    parser.add_argument('--ckpt-dir', default=str(START_DIR / 'ckpt' / 'chiplm-2048'),
                        help='checkpoint directory (resumes from last.pt automatically)')
    parser.add_argument('--save-every', type=int, default=1000,
                        help='save last.pt every N steps; final.pt is written at the end')
    parser.add_argument('--compile', action='store_true',
                        help='torch.compile the model forward (off by default for portability)')
    parser.add_argument('--compile-step', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='torch.compile forward + loss + backward as one graph '
                             '(default: on for CUDA, off for CPU)')
    parser.add_argument('--compile-mode', default='reduce-overhead',
                        choices=('default', 'reduce-overhead', 'max-autotune', 'auto'),
                        help='torch.compile mode (default: reduce-overhead, uses CUDA graphs '
                             'with --compile-step)')
    parser.add_argument('--fused-ce', dest='fused_linear_ce',
                        action='store_true', default=None,
                        help='force fused linear cross-entropy (default: auto on CUDA)')
    parser.add_argument('--no-fused-ce', dest='fused_linear_ce',
                        action='store_false',
                        help='disable fused linear cross-entropy')
    parser.add_argument('--ce-chunk', type=int, default=2048, metavar='TOKENS',
                        help='fused-CE backward recompute chunk in tokens (default 2048). '
                             '2048 measured slightly faster than 512 in both compiled and eager '
                             'training; with --no-fused-ce larger chunks are also faster. '
                             '0 = auto')
    parser.add_argument('--gradient-checkpointing', dest='gradient_checkpointing',
                        action='store_true', default=None,
                        help='force activation checkpointing (default: auto by VRAM budget)')
    parser.add_argument('--no-gradient-checkpointing', dest='gradient_checkpointing',
                        action='store_false',
                        help='disable activation checkpointing')
    parser.add_argument('--prefetch-batches', type=int, default=None,
                        help='background data prefetch depth (default: auto, 2 on CUDA)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-amp', action='store_true',
                        help='disable autocast on CUDA')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.compile_step is None:
        args.compile_step = str(args.device).startswith('cuda')

    tokenizer_path = Path(args.tokenizer).expanduser().resolve()
    if not tokenizer_path.is_file():
        raise SystemExit(
            f'Tokenizer not found: {tokenizer_path}\n'
            'Run start/train_tokenizer.py first or pass --tokenizer.')
    tokenizer = PackedTokenizer().load(str(tokenizer_path))
    eos_id = tokenizer.fast_tokenizer.eos_token_id
    if eos_id is None:
        raise SystemExit(f'{tokenizer_path}: tokenizer has no EOS token id')
    tokenizer.ensure_escape()
    print(f'[tokenizer] {tokenizer_path.name} | vocab={tokenizer.vocab_size} | '
          f'eos={tokenizer.token_eos!r} ({eos_id}) | safe_escape={tokenizer.safe_escape!r}')

    data_path = Path(args.data).expanduser()
    if not data_path.exists():
        raise SystemExit(f'Data path not found: {data_path}')
    exclude: dict[str, list[str]] = {}
    for field, value in args.exclude:
        exclude.setdefault(field, []).append(value)
    dataset = TextFileDataset(
        str(data_path),
        tokenizer=tokenizer,
        seq_len=args.context,
        drop_last=False,
        segment=False,
        exclude=exclude or None,
    )
    exclude_desc = ', '.join(f'{field}={values}' for field, values in exclude.items()) or 'none'
    print(f'[data] {data_path} | documents={len(dataset):,} | '
          f'clean={dataset.dataset_type} | exclude={exclude_desc}')

    ckpt_dir = Path(args.ckpt_dir).expanduser()
    last_ckpt = ckpt_dir / 'last.pt'
    fuse_qkv = True
    if last_ckpt.is_file() and checkpoint_uses_legacy_qkv(last_ckpt):
        fuse_qkv = False
        print(f'[model] legacy q/k/v checkpoint found at {last_ckpt}; '
              'resuming with non-fused attention to keep optimizer state.')
    model = ChipLM(vocab_size=tokenizer.vocab_size, fuse_qkv=fuse_qkv)
    print(f'[model] ChipLM | parameters={model.count_params():,} '
          f'({model.count_params(human_readable=True)}) | '
          f'attention={"fused qkv" if fuse_qkv else "separate q/k/v"}')

    config = PretrainConfig(
        compiled=args.compile,
        compile_step=args.compile_step,
        compile_mode=args.compile_mode,
        fused_linear_ce=args.fused_linear_ce,
        ce_chunk_size=args.ce_chunk or None,
        gradient_checkpointing=args.gradient_checkpointing,
        prefetch_batches=args.prefetch_batches,
        use_muon=True,
        joint_optimizer=True,
        target_context=args.context,
        progressive_context=False,
        step_mode=args.step_mode,
        global_batch_tokens=args.batch_tokens,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_accum_steps=args.grad_accum,
        ckpt_dir=str(ckpt_dir),
        save_every_steps=args.save_every,
        keep_last=2,
        sanity_every_steps=5000,
        sanity_prompts=['The','人工智能'],
        use_progress=True,
    )
    pipeline = PretrainPipeline(model, tokenizer=tokenizer, config=config,
                                device=args.device, seed=args.seed)
    print(f'[train] device={pipeline.device} context={args.context} '
          f'batch_tokens={args.batch_tokens} epochs={args.epochs} '
          f'steps/epoch={args.steps or "full plan"} step_mode={args.step_mode} '
          f'amp={not args.no_amp} compile_step={args.compile_step} '
          f'compile_mode={args.compile_mode if args.compile_step else "off"}')
    if args.grad_accum > 1:
        print(f'[train] grad_accum={args.grad_accum}: one optimizer step splits '
              f'the global_batch_tokens batch into at most {args.grad_accum} '
              f'micro-batches; increase --batch-tokens to make accumulation effective')

    metrics = pipeline.train(
        dataset,
        num_epochs=args.epochs,
        steps_per_epoch=args.steps,
        use_amp=not args.no_amp,
    )
    for name, value in sorted(metrics.items()):
        print(f'{name}: {value}')


if __name__ == '__main__':
    main()
