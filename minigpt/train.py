"""Train MiniGPT on a text file.

    python scripts/download_data.py
    python -m minigpt.train --data data/input.txt --max-iters 3000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])  # targets are inputs shifted by one
    return x.to(device), y.to(device)


def lr_schedule(step: int, max_lr: float, warmup: int, max_steps: int, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to min_ratio * max_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss(model: GPT, splits: dict, cfg: GPTConfig, batch_size: int, device: str, iters: int = 50) -> dict:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(data, cfg.block_size, batch_size, device)
            losses[k] = model(x, y)[1].item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-iters", type=int, default=3000)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    text = Path(args.data).read_text(encoding="utf-8")
    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        tokenizer = BPETokenizer.load(tok_path)
    else:
        print("Training BPE tokenizer...")
        tokenizer = BPETokenizer()
        tokenizer.train(text[:200_000], args.vocab_size)  # a sample is enough to learn merges
        tokenizer.save(tok_path)

    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"{len(text):,} chars -> {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
    n = int(0.9 * len(ids))
    splits = {"train": ids[:n], "val": ids[n:]}

    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(device)
    print(f"Model: {model.num_params() / 1e6:.2f}M parameters on {device}")

    # weight decay on matrices only, not on biases / LayerNorm / embeddings' 1-D params
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))

    history, best_val, start = [], float("inf"), time.time()
    for step in range(args.max_iters + 1):
        for g in opt.param_groups:
            g["lr"] = lr_schedule(step, args.lr, warmup=100, max_steps=args.max_iters)

        if step % args.eval_interval == 0:
            losses = estimate_loss(model, splits, cfg, args.batch_size, device)
            history.append({"step": step, **losses})
            print(f"step {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                  f"| {time.time() - start:.0f}s")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "config": asdict(cfg)}, out / "model.pt")
        if step == args.max_iters:
            break

        x, y = get_batch(splits["train"], cfg.block_size, args.batch_size, device)
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best val loss {best_val:.3f} (perplexity {math.exp(best_val):.1f})")


if __name__ == "__main__":
    main()
