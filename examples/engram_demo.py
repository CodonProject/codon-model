'''
Small end-to-end sanity demo for Engram (arXiv:2601.07372).

Task: a key-value association. Each example is

    [BOS, filler x5, TOPIC, QUERY] -> predict ANSWER

There are 200 (TOPIC, ANSWER) pairs and the target only depends on the topic
(the query marker is constant). A tiny causal transformer must learn the
association in its dense weights; Engram can store it in a bigram table
``(TOPIC, QUERY) -> ANSWER`` and inject it through the gate.

This is a smoke test / intuition demo, not a benchmark: it checks that the
module trains, that gradients reach the sparse table, and roughly compares
optimization speed with a parameter-matched baseline.

Run:
    python examples/engram_demo.py --steps 300
    python examples/engram_demo.py --steps 300 --no-engram
'''
import argparse
import os
import sys
import time

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import torch.nn.functional as F

from codon.block.engram import Engram, EngramConfig


# --------------------------------------------------------------------- task
N_FILLERS = 16
BOS, PAD, QUERY, EOS = 0, 1, 2, 3
TOPIC_START = 4
SEQ_LEN = 8


def vocab_size(n_pairs: int) -> int:
    return TOPIC_START + 2 * n_pairs + N_FILLERS


def make_batch(batch_size: int, n_pairs: int, generator: torch.Generator, device: torch.device):
    answer_start = TOPIC_START + n_pairs
    filler_start = answer_start + n_pairs
    topics = torch.randint(0, n_pairs, (batch_size,), generator=generator, device=device)
    answers = topics + answer_start
    fillers = torch.randint(
        filler_start, filler_start + N_FILLERS, (batch_size, SEQ_LEN - 2),
        generator=generator, device=device,
    )
    ids = torch.empty(batch_size, SEQ_LEN, dtype=torch.long, device=device)
    ids[:, 0] = BOS
    ids[:, 1:SEQ_LEN - 1] = fillers
    ids[:, SEQ_LEN - 2] = topics + TOPIC_START
    ids[:, SEQ_LEN - 1] = QUERY
    return ids, answers


# -------------------------------------------------------------------- model
class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        length = x.shape[1]
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
        )
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 2,
        engram: Engram = None,
        engram_layer: int = 1,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.engram = engram
        self.engram_layer = engram_layer
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, indices: torch.Tensor = None):
        x = self.embed(input_ids)
        for layer, block in enumerate(self.blocks):
            x = block(x)
            if self.engram is not None and layer == self.engram_layer:
                x = self.engram(x, input_ids=input_ids, indices=indices).hidden_states
        return self.head(self.ln_f(x))


# ----------------------------------------------------------------- training
def run(use_engram: bool, args, device):
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)

    engram = None
    if use_engram:
        config = EngramConfig(
            vocab_size=vocab_size(args.pairs),
            hidden_size=args.d_model,
            ngram_orders=(2, 3),
            num_heads=4,
            head_dim=24,
            table_size=8191,
            zero_init_output=False,
            conv_zero_init=False,  # smoke test: let conv co-adapt with W_V
        )
        engram = Engram(config)
        print(f'Engram: {engram.extra_repr()}')

    model = TinyLM(
        vocab_size(args.pairs),
        d_model=args.d_model,
        n_heads=4,
        n_layers=args.layers,
        engram=engram,
        engram_layer=1,
    ).to(device)

    engram_ids = set()
    if engram is not None:
        engram_ids = {id(p) for p in engram.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in engram_ids]
    groups = [{'params': backbone, 'weight_decay': 0.01}]
    if engram is not None:
        groups.append({
            'params': engram.embedding_parameters(),
            'lr': args.lr * 5,
            'weight_decay': 0.0,
        })
    optimizer = torch.optim.AdamW(groups, lr=args.lr)

    start = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        ids, target = make_batch(args.batch, args.pairs, generator, device)
        logits = model(ids)[:, -1, :]
        loss = F.cross_entropy(logits, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone, 1.0)
        if engram is not None:
            torch.nn.utils.clip_grad_norm_(engram.parameters(), 1.0)
        optimizer.step()

        if step % args.log_every == 0 or step == 1:
            acc = (logits.argmax(-1) == target).float().mean().item()
            print(f'  step {step:4d} | train loss {loss.item():.4f} | train acc {acc:.3f}')

    model.eval()
    with torch.no_grad():
        val_ids, val_target = make_batch(
            2048, args.pairs, torch.Generator(device=device).manual_seed(999), device
        )
        val_logits = model(val_ids)[:, -1, :]
        val_loss = F.cross_entropy(val_logits, val_target).item()
        val_acc = (val_logits.argmax(-1) == val_target).float().mean().item()

    total = sum(p.numel() for p in model.parameters())
    active = total if engram is None else total - engram.sparse_parameter_count
    print(
        f'  final | val loss {val_loss:.4f} | val acc {val_acc:.3f} | '
        f'total params {total:,} | active params {active:,} | {time.time() - start:.1f}s'
    )
    return val_loss, val_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--pairs', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--d-model', type=int, default=96)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--no-engram', action='store_true', help='run only the baseline')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f'device: {device} | vocab {vocab_size(args.pairs)} | pairs {args.pairs} | seq_len {SEQ_LEN}')

    results = {}
    if not args.no_engram:
        print('\n=== baseline transformer (no Engram) ===')
        results['baseline'] = run(False, args, device)
        print('\n=== transformer + Engram (layer 1) ===')
        results['engram'] = run(True, args, device)
        b_loss, b_acc = results['baseline']
        e_loss, e_acc = results['engram']
        print(
            f'\nsummary: baseline val acc {b_acc:.3f} (loss {b_loss:.4f}) | '
            f'Engram val acc {e_acc:.3f} (loss {e_loss:.4f})'
        )
    else:
        print('\n=== baseline transformer (no Engram) ===')
        run(False, args, device)


if __name__ == '__main__':
    main()
