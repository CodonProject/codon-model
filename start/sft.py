'''Supervised fine-tune ChipLM with ``SFTPipeline`` and ``CodonSFT``.

``--data`` accepts an SFT jsonl / json / parquet file or a folder of them
(auto-detected formats: session, OpenAI ``messages`` / ShareGPT ``conversations``,
or single-turn QA columns). By default the small ``Fable-5-Chat`` subset is used
so the script runs out of the box; pass a folder (e.g. ``D:/Datasets/SFT``) to
train on more data. Note that ``CodonSFT`` loads every row into memory, so very
large folders are expensive; pass one file or a prepared subset folder instead.

The model starts from the latest ChipLM pretrain checkpoint under
``start/ckpt/chiplm-2048`` (``final.pt`` then ``last.pt``), falling back to
``start/ckpt/chiplm-512`` for older runs, unless ``--init-from`` or
``--scratch`` is given. Training resumes automatically from ``<ckpt-dir>/last.pt``
when it exists.

Examples:
    python start/sft.py
    python start/sft.py --data D:/Datasets/SFT --batch-size 4 --steps 1000
    python start/sft.py --data D:/Datasets/SFT/armand0e_Fable-5-Chat.jsonl --steps 100
    python start/sft.py --init-from start/ckpt/chiplm-2048/last.pt --lr 1e-4
    python start/sft.py --scratch --epochs 1 --lr 5e-5
    python start/sft.py --compile --probe-every 500
'''
from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import sys
import tempfile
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

from codon.data.sft import CodonSFT
from codon.pipeline.sft import SFTConfig, SFTPipeline, SFTStage
from codon.utils.tokens import PackedTokenizer
from start.build_decoder import ChipLM, checkpoint_uses_legacy_qkv


START_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = 'D:/Datasets/SFT/armand0e_Fable-5-Chat.jsonl'
PRETRAIN_CKPT_DIRS = (
    START_DIR / 'ckpt' / 'chiplm-2048',
    START_DIR / 'ckpt' / 'chiplm-512',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=DEFAULT_DATA,
                        help='SFT .jsonl/.json/.parquet file, or a folder of them')
    parser.add_argument('--tokenizer', default=str(START_DIR / 'tokenizer.ctok'),
                        help='PackedTokenizer .ctok archive')
    parser.add_argument('--context', type=int, default=512,
                        help='pad_length / training context length; default 512')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='conversations per batch (pre-batched by CodonSFT); default 4')
    parser.add_argument('--epochs', type=int, default=1, help='number of epochs')
    parser.add_argument('--steps', type=int, default=None,
                        help='stop after N steps per epoch (default: full epoch)')
    parser.add_argument('--lr', type=float, default=5e-5, help='peak learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--grad-clip-norm', type=float, default=1.0)
    parser.add_argument('--grad-accum', type=int, default=1,
                        help='gradient accumulation micro-batches per optimizer step')
    parser.add_argument('--ckpt-dir', default=str(START_DIR / 'ckpt' / 'chiplm-sft'),
                        help='checkpoint directory (resumes from last.pt automatically)')
    parser.add_argument('--save-every', type=int, default=500,
                        help='save last.pt every N steps; final.pt is written at the end')
    parser.add_argument('--probe-every', type=int, default=0,
                        help='chat probe every N steps (0 disables probes)')
    parser.add_argument('--compile', action='store_true',
                        help='torch.compile the model forward (off by default for portability)')
    parser.add_argument('--compile-step', action='store_true',
                        help='torch.compile forward + loss + backward as one graph')
    parser.add_argument('--compile-mode', default='default',
                        choices=('default', 'reduce-overhead', 'max-autotune', 'auto'),
                        help='torch.compile mode (default: default)')
    parser.add_argument('--fused-ce', dest='fused_linear_ce',
                        action='store_true', default=None,
                        help='force fused linear cross-entropy (default: auto on CUDA)')
    parser.add_argument('--no-fused-ce', dest='fused_linear_ce',
                        action='store_false',
                        help='disable fused linear cross-entropy')
    parser.add_argument('--ce-chunk', type=int, default=512, metavar='TOKENS',
                        help='fused-CE backward recompute chunk in tokens (default 512). '
                             'With the Triton fused path 512 measured faster than 2048 on an '
                             '8 GB GPU; with --no-fused-ce larger chunks (e.g. 2048) are faster. '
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
    init_group = parser.add_mutually_exclusive_group()
    init_group.add_argument('--init-from', default=None,
                        help='checkpoint (.pt from PretrainPipeline/SFTPipeline) to initialize the model')
    init_group.add_argument('--scratch', action='store_true',
                        help='ignore the pretrain checkpoint and start from random weights')
    return parser.parse_args()


def load_model_state(path: Path) -> dict:
    '''Read the model tensors from a pipeline checkpoint or a plain state_dict.'''
    obj = torch.load(str(path), map_location='cpu', weights_only=False)
    if isinstance(obj, dict) and '__pipeline__' in obj:
        payload = obj.get('payload')
        if not isinstance(payload, dict) or not isinstance(payload.get('model'), dict):
            raise SystemExit(f'No model state in pipeline checkpoint: {path}')
        obj = payload['model']
    else:
        if isinstance(obj, dict):
            for key in ('model', 'model_state_dict', 'state_dict'):
                if isinstance(obj.get(key), dict):
                    obj = obj[key]
                    break
        if not isinstance(obj, dict):
            raise SystemExit(f'No model state dict found in: {path}')
    return {k.replace('_orig_mod.', ''): v for k, v in obj.items()}


def find_pretrain_checkpoint() -> Path | None:
    for directory in PRETRAIN_CKPT_DIRS:
        for name in ('final.pt', 'last.pt'):
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


@contextlib.contextmanager
def data_folder(path: Path):
    '''CodonSFT takes a folder; expose a single data file as a one-file folder.'''
    if path.is_dir():
        yield str(path)
        return
    with tempfile.TemporaryDirectory(prefix='.codon_sft_', dir=str(path.parent)) as tmp:
        target = Path(tmp) / path.name
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
        yield tmp


def main() -> None:
    args = parse_args()

    tokenizer_path = Path(args.tokenizer).expanduser().resolve()
    if not tokenizer_path.is_file():
        raise SystemExit(
            f'Tokenizer not found: {tokenizer_path}\n'
            'Run start/train_tokenizer.py first or pass --tokenizer.')
    tokenizer = PackedTokenizer().load(str(tokenizer_path))
    tokenizer.ensure_escape()
    print(f'[tokenizer] {tokenizer_path.name} | vocab={tokenizer.vocab_size} | '
          f'eos={tokenizer.token_eos!r} ({tokenizer.fast_tokenizer.eos_token_id}) | '
          f'safe_escape={tokenizer.safe_escape!r}')

    data_path = Path(args.data).expanduser()
    if not data_path.exists():
        raise SystemExit(f'Data path not found: {data_path}')
    with data_folder(data_path) as folder:
        dataset = CodonSFT(
            folder=folder,
            tokenizer=tokenizer,
            pad_length=args.context,
            batch_size=args.batch_size,
        )
    print(f'[data] {data_path} | conversations={len(dataset.groups):,} | '
          f'batches/epoch={len(dataset):,} | context={args.context} | batch_size={args.batch_size}')

    ckpt_dir = Path(args.ckpt_dir).expanduser()
    last_ckpt = ckpt_dir / 'last.pt'
    fuse_qkv = True
    if last_ckpt.is_file() and checkpoint_uses_legacy_qkv(last_ckpt):
        fuse_qkv = False
        print(f'[model] legacy q/k/v checkpoint found at {last_ckpt}; '
              'resuming with non-fused attention to keep optimizer state.')
    model = ChipLM(vocab_size=tokenizer.vocab_size, fuse_qkv=fuse_qkv)
    init_path = Path(args.init_from).expanduser() if args.init_from else None
    if init_path is None and not args.scratch:
        init_path = find_pretrain_checkpoint()
        if init_path is None:
            searched = ', '.join(str(d) for d in PRETRAIN_CKPT_DIRS)
            print(f'[init] no pretrain checkpoint under {searched}; training from scratch')
    if init_path is not None:
        if not init_path.is_file():
            raise SystemExit(f'Checkpoint not found: {init_path}')
        state = load_model_state(init_path)
        model.load_state_dict(state, strict=True)
        print(f'[init] loaded {len(state)} tensors from {init_path}')
    print(f'[model] ChipLM | parameters={model.count_params():,} '
          f'({model.count_params(human_readable=True)}) | '
          f'attention={"fused qkv" if fuse_qkv else "separate q/k/v"}')

    config = SFTConfig(
        compiled=args.compile,
        compile_step=args.compile_step,
        compile_mode=args.compile_mode,
        fused_linear_ce=args.fused_linear_ce,
        ce_chunk_size=args.ce_chunk or None,
        gradient_checkpointing=args.gradient_checkpointing,
        prefetch_batches=args.prefetch_batches,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_accum_steps=args.grad_accum,
        warmup_steps=args.warmup_steps,
        grad_clip_norm=args.grad_clip_norm,
        ckpt_dir=str(ckpt_dir),
        save_every_steps=args.save_every,
        keep_last=2,
        probe_every_steps=args.probe_every,
        use_progress=True,
        pad_length=args.context,
        batch_size=args.batch_size,
    )
    stage = SFTStage(name='sft', dataset=dataset, epochs=1)
    pipeline = SFTPipeline(model, tokenizer=tokenizer, stages=[stage], config=config,
                           device=args.device, seed=args.seed)
    print(f'[train] device={pipeline.device} context={args.context} '
          f'batch_size={args.batch_size} epochs={args.epochs} '
          f'steps/epoch={args.steps or len(dataset)} amp={not args.no_amp} '
          f'compile={args.compile}')

    metrics = pipeline.train(
        num_epochs=args.epochs,
        steps_per_epoch=args.steps,
        use_amp=not args.no_amp,
    )
    for name, value in sorted(metrics.items()):
        print(f'{name}: {value}')


if __name__ == '__main__':
    main()
