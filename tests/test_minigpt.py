import math

import pytest
import torch

from minigpt.model import GPT, GPTConfig
from minigpt.tokenizer import BPETokenizer
from minigpt.train import lr_schedule

TEXT = "the cat sat on the mat. the cat ate the rat. " * 20


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=300, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    return GPT(cfg)


def test_bpe_roundtrip_and_compression():
    tok = BPETokenizer()
    tok.train(TEXT, vocab_size=300)
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode()) / 2  # merges compress repeated text


def test_bpe_handles_unseen_unicode(tmp_path):
    tok = BPETokenizer()
    tok.train(TEXT, vocab_size=280)
    s = "héllo 世界 🙂"
    assert tok.decode(tok.encode(s)) == s
    tok.save(tmp_path / "t.json")
    assert BPETokenizer.load(tmp_path / "t.json").encode(TEXT) == tok.encode(TEXT)


def test_forward_shapes_and_initial_loss(tiny):
    x = torch.randint(0, 300, (4, 16))
    logits, loss, caches = tiny(x, x)
    assert logits.shape == (4, 16, 300)
    assert len(caches) == 2
    # an untrained model should be close to uniform: loss ~ ln(vocab)
    assert abs(loss.item() - math.log(300)) < 0.5


def test_causal_mask_blocks_future_tokens(tiny):
    tiny.eval()
    x = torch.randint(0, 300, (1, 10))
    y = x.clone()
    y[0, 7:] = (y[0, 7:] + 1) % 300  # change only future tokens
    a, _, _ = tiny(x)
    b, _, _ = tiny(y)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-6)
    assert not torch.allclose(a[0, 7:], b[0, 7:])


def test_kv_cache_matches_full_recompute(tiny):
    prompt = torch.randint(0, 300, (1, 5))
    torch.manual_seed(1)
    cached = tiny.generate(prompt, 8, use_cache=True)
    torch.manual_seed(1)
    full = tiny.generate(prompt, 8, use_cache=False)
    assert torch.equal(cached, full)


def test_generate_beyond_block_size(tiny):
    out = tiny.generate(torch.zeros(1, 1, dtype=torch.long), 30)
    assert out.shape == (1, 31)


def test_model_can_overfit_small_batch(tiny):
    x = torch.randint(0, 300, (2, 16))
    opt = torch.optim.AdamW(tiny.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss, _ = tiny(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3


def test_lr_schedule_warmup_and_decay():
    assert lr_schedule(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert lr_schedule(9, 1.0, 10, 100) == pytest.approx(1.0)
    assert lr_schedule(100, 1.0, 10, 100) == pytest.approx(0.1)
    assert lr_schedule(50, 1.0, 10, 100) < 1.0
