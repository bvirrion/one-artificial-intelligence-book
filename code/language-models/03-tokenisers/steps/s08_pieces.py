import re
from collections import Counter
from itertools import pairwise

from lab.data import DATA
from lab.tokenizer import _merge as merge

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")[:40_000]
ids = list(text.encode("utf8"))
vocab = {i: bytes([i]) for i in range(256)}
for new in range(256, 296):
    counts = Counter(pairwise(ids))
    pair = min(counts, key=lambda p: (-counts[p], p))
    ids = merge(ids, pair, new)
    vocab[new] = vocab[pair[0]] + vocab[pair[1]]
print([vocab[i].decode("utf8") for i in range(256, 268)])
print(f"{len(text)} characters, {len(ids)} tokens after 40 merges")
print("merges across words:", [vocab[i].decode("utf8") for i in range(256, 296) if b" " in vocab[i][1:]])

PIECE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")

print(PIECE.findall("The cell's 2 forms (see above)\n\nmeet."))
pieces = {tuple(p.encode("utf8")): n for p, n in Counter(PIECE.findall(text)).items()}
print(f"{len(pieces)} different pieces")
piece_vocab = {i: bytes([i]) for i in range(256)}
for new in range(256, 296):
    counts = Counter()
    for piece, n in pieces.items():
        for pair in pairwise(piece):
            counts[pair] += n
    best = min(counts, key=lambda p: (-counts[p], p))
    pieces = {tuple(merge(list(piece), best, new)): n for piece, n in pieces.items()}
    piece_vocab[new] = piece_vocab[best[0]] + piece_vocab[best[1]]
print([piece_vocab[i].decode("utf8") for i in range(256, 268)])
print(f"{sum(len(p) * n for p, n in pieces.items())} tokens after 40 merges, with pieces")
print("merges across words:", [piece_vocab[i].decode("utf8") for i in range(256, 296) if b" " in piece_vocab[i][1:]])
