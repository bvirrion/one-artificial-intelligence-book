"""Byte-pair encoding, as built in One Artificial Intelligence Book 5, chapter 6.

Text is split into pieces (a word with its leading space, or a run of other characters); training repeatedly merges the
most frequent adjacent pair inside pieces. Merges are stored as a list of id pairs. Token ids 0-255 are raw bytes.
"""
import json
import re
from collections import Counter
from pathlib import Path

PIECE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = {tuple(p): 256 + i for i, p in enumerate(merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), i in self.merges.items():
            self.vocab[i] = self.vocab[a] + self.vocab[b]
        self.cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_piece(self, piece: str) -> list[int]:
        ids = list(piece.encode("utf8"))
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:], strict=False), key=lambda p: self.merges.get(p, 1 << 60))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in PIECE.findall(text):
            if piece not in self.cache:
                self.cache[piece] = self._encode_piece(piece)
            out += self.cache[piece]
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf8", errors="replace")

    def token_text(self, i: int) -> str:
        return self.vocab[i].decode("utf8", errors="replace")

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        return cls([tuple(p) for p in json.loads(Path(path).read_text())])


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(text: str, vocab_size: int) -> list[tuple[int, int]]:
    """Return the merges, most frequent pair first (ties broken by the smaller pair, so training is deterministic)."""
    pieces = {tuple(p.encode("utf8")): n for p, n in Counter(PIECE.findall(text)).items()}
    merges: list[tuple[int, int]] = []
    for new in range(256, vocab_size):
        counts: Counter = Counter()
        for ids, n in pieces.items():
            for pair in zip(ids, ids[1:], strict=False):
                counts[pair] += n
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        pieces = {tuple(_merge(list(ids), best, new)): n for ids, n in pieces.items()}
    return merges
