"""Exercise 8: does merge order have to be rank? Compare rank, leftmost-first and greedy longest match."""
from itertools import pairwise

from lab.data import DATA
from lab.tokenizer import PIECE, Tokenizer, _merge

tok = Tokenizer.load(DATA / "merges_512.json")
text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
held = text[int(0.9 * len(text)) :]
pieces = PIECE.findall(held)
known = {tok.vocab[i]: i for i in tok.vocab}
longest = max(map(len, known))


def leftmost(piece):
    ids = list(piece.encode("utf8"))
    while True:
        pair = next((p for p in pairwise(ids) if p in tok.merges), None)
        if pair is None:
            return ids
        ids = _merge(ids, pair, tok.merges[pair])


def longest_match(piece):
    raw, out, i = piece.encode("utf8"), [], 0
    while i < len(raw):
        for size in range(min(longest, len(raw) - i), 0, -1):
            if raw[i : i + size] in known:
                out.append(known[raw[i : i + size]])
                i += size
                break
    return out


def fewest(piece):
    raw = piece.encode("utf8")
    best = [(0, None)] + [(1 << 60, None)] * len(raw)
    for end in range(1, len(raw) + 1):
        for size in range(1, min(longest, end) + 1):
            if raw[end - size : end] in known and best[end - size][0] + 1 < best[end][0]:
                best[end] = (best[end - size][0] + 1, size)
    out, end = [], len(raw)
    while end:
        size = best[end][1]
        out.append(known[raw[end - size : end]])
        end -= size
    return out[::-1]


METHODS = (
    ("by rank", tok._encode_piece),
    ("leftmost first", leftmost),
    ("longest match", longest_match),
    ("fewest", fewest),
)
for name, fn in METHODS:
    total = sum(len(fn(p)) for p in pieces)
    ok = b"".join(tok.vocab[i] for p in pieces for i in fn(p)) == held.encode()
    print(f"{name:15} {total} tokens, {total / len(held):.4f} per character, round trip {ok}")
