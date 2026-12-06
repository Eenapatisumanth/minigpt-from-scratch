"""Generate text and plot attention maps from a trained checkpoint.

    python -m minigpt.sample --prompt "ROMEO:" --tokens 300
    python -m minigpt.sample --prompt "To be, or not to be" --attention assets/attention.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def load(ckpt_dir: str) -> tuple[GPT, BPETokenizer]:
    ckpt = torch.load(Path(ckpt_dir) / "model.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, BPETokenizer.load(Path(ckpt_dir) / "tokenizer.json")


def plot_attention(model: GPT, tokenizer: BPETokenizer, prompt: str, path: str, layer: int = -1) -> None:
    import matplotlib.pyplot as plt

    ids = tokenizer.encode(prompt)
    model(torch.tensor([ids]))
    att = model.blocks[layer].attn.last_attn[0]  # (n_head, T, T)
    labels = [tokenizer.decode([i]).replace("\n", "\\n") for i in ids]
    n_head = att.size(0)
    fig, axes = plt.subplots(1, n_head, figsize=(4 * n_head, 4))
    for h, ax in enumerate(axes if n_head > 1 else [axes]):
        ax.imshow(att[h].numpy(), cmap="viridis")
        ax.set_title(f"head {h}")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
    fig.suptitle(f"Causal self-attention, layer {layer % len(model.blocks)}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--attention", help="save an attention heatmap for the prompt to this path")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model, tokenizer = load(args.ckpt)
    if args.attention:
        plot_attention(model, tokenizer, args.prompt, args.attention)
        return
    idx = torch.tensor([tokenizer.encode(args.prompt)])
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
