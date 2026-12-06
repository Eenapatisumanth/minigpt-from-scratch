# MiniGPT from Scratch

A GPT-style language model built from first principles in PyTorch: a **byte-level BPE tokenizer**, **causal multi-head self-attention**, transformer blocks, **KV-cached generation** and attention visualisation. I wrote it without `nn.Transformer` or Hugging Face so I could understand every component of a modern LLM. The model is trained on the Tiny Shakespeare corpus.

## What's implemented

| Component | File | Details |
|---|---|---|
| BPE tokenizer | `minigpt/tokenizer.py` | Byte-level, so there is never an unknown token. Learns merges by pair frequency, encodes by merge priority, and saves and loads as JSON. |
| Self-attention | `minigpt/model.py` | Fused QKV projection, `softmax(QKᵀ/√d)·V`, causal mask, multiple heads |
| Transformer block | `minigpt/model.py` | Pre-LayerNorm, residual connections, a 4× GELU MLP and dropout |
| GPT model | `minigpt/model.py` | Token and learned positional embeddings, weight tying between the embedding and output head, GPT-2-style initialisation |
| KV cache | `minigpt/model.py` | Generation reuses past keys and values, so each new token costs O(T) instead of O(T²). It falls back to a sliding window once the context is full. |
| Sampling | `minigpt/model.py` | Temperature and top-k sampling |
| Training | `minigpt/train.py` | AdamW with decoupled weight decay (not applied to biases or LayerNorm), linear warmup plus cosine LR decay, gradient clipping, best-checkpoint saving |
| Visualisation | `minigpt/sample.py` | Attention heatmaps for each head |

## Results

Trained for 2,000 steps on a **2-core CPU in about 10 minutes**, with 0.88M parameters: 4 layers, 4 heads, 128-dimensional embeddings, context of 128 tokens, and a vocabulary of 512 BPE tokens.

- The tokenizer compresses text to **1.95 characters per token**: 1.1M characters become 571K tokens.
- **Validation loss: 6.26 → 3.15** (perplexity 23.3, compared with 512 for uniform guessing)

![loss curve](minigpt-from-scratch/assets/loss_curve.png)

Sample output after training (prompt `ROMEO:`, temperature 0.8, top-k 40):

```
ROMEO: there ine in my sunnight!
Your give the obegn, by the pillaction,
Most hard the prince and hatede of the sea,
To give of a night childrent wit?
Wherefore will in the sorrow king a foot,
```

The model has learned the structure of a play (speaker names, line breaks, verse rhythm and punctuation) and mostly real words, but not long-range meaning. That is expected for a model under 1M parameters trained for 10 minutes on a CPU. Scaling it up is the obvious next step; see below.

**Attention maps** (last layer, prompt "KING HENRY: What say you, my lords?"). The lower-triangular pattern is the causal mask at work. Some heads focus on the previous token, while others look back to earlier words such as "What":

![attention](minigpt-from-scratch/assets/attention.png)

## Tests

`pytest` runs 8 tests in a few seconds without a GPU:

- The BPE round-trip is lossless, including on unseen Unicode and emoji, and repeated text gets compressed
- An untrained model's loss is about `ln(vocab_size)`, a standard sanity check
- **The causal mask holds:** changing future tokens never changes the logits at earlier positions
- **The KV cache is exact:** cached generation produces the same tokens as full recomputation
- Generation works past the context length, the model can overfit a tiny batch (proving gradients flow), and the LR schedule has the right warmup and decay shape

## Usage

```bash
git clone https://github.com/Eenapatisumanth/minigpt-from-scratch.git
cd minigpt-from-scratch/minigpt-from-scratch

pip install -r requirements.txt
python scripts/download_data.py                       # Tiny Shakespeare, ~1 MB
python -m minigpt.train --max-iters 2000              # ~10 min on CPU
python -m minigpt.sample --prompt "ROMEO:" --tokens 300
python -m minigpt.sample --prompt "To be, or not to be" --attention assets/attention.png

# a bigger model if you have a GPU:
python -m minigpt.train --n-layer 6 --n-head 6 --n-embd 384 --block-size 256 --max-iters 5000
```

## What I learned

- Why attention scores are divided by √d: without it, the softmax saturates and gradients vanish
- Why Pre-LN is more stable than the original Post-LN arrangement in deeper models
- How a KV cache turns generation from quadratic to linear work per token, and how positions must be offset when only the newest token is fed in
- Why the tokenizer shapes everything: BPE roughly halves sequence length compared with characters, so the same context window sees twice as much text

## Next steps

Rotary position embeddings (RoPE), Flash Attention via `F.scaled_dot_product_attention`, mixed-precision training, and a larger model trained on a GPU.
