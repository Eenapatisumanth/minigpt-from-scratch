"""Byte-level Byte Pair Encoding (BPE) tokenizer, written from scratch.

Training starts from the 256 raw byte values and repeatedly merges the most
frequent adjacent pair of tokens into a new token. Encoding applies the learned
merges in the order they were learned. Because the base vocabulary is bytes,
any UTF-8 string can be encoded, so there is never an unknown token.
"""
from __future__ import annotations

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path


def _pair_counts(ids: list[int], counts: Counter | None = None) -> Counter:
    counts = counts if counts is not None else Counter()
    counts.update(pairwise(ids))
    return counts


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        ids = list(text.encode("utf-8"))
        for new_id in range(256, vocab_size):
            counts = _pair_counts(ids)
            if not counts:
                break
            pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            ids = _merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (new_id - 256) % 50 == 0:
                print(f"merge {new_id - 255}: {self.vocab[new_id]!r} ({freq} occurrences)")

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            # pick the pair that was learned earliest (lowest merge id)
            pair = min(set(pairwise(ids)), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": [[a, b, c] for (a, b), c in self.merges.items()]}))

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        tok = cls()
        for a, b, c in json.loads(Path(path).read_text())["merges"]:
            tok.merges[(a, b)] = c
            tok.vocab[c] = tok.vocab[a] + tok.vocab[b]
        return tok
