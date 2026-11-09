"""Exercise 5: should the space go before the word, or after it? Same vocabulary, both ways."""
import re
from collections import Counter
from itertools import pairwise

from lab.data import DATA
from lab.tokenizer import PIECE, _merge

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
cut = int(0.9 * len(text))
fit, held = text[:cut], text[cut:]
AFTER = re.compile(r"[A-Za-z]+ ?|[0-9]+ ?|[^A-Za-z0-9\s]+ ?|\s+")


def run(regex, merges=256):
    pieces = {tuple(p.encode("utf8")): n for p, n in Counter(regex.findall(fit)).items()}
    table = {}
    for new in range(256, 256 + merges):
        counts = Counter()
        for piece, n in pieces.items():
            for pair in pairwise(piece):
                counts[pair] += n
        best = min(counts, key=lambda p: (-counts[p], p))
        table[best] = new
        pieces = {tuple(_merge(list(piece), best, new)): n for piece, n in pieces.items()}
    total = 0
    for piece, n in Counter(regex.findall(held)).items():
        ids = list(piece.encode("utf8"))
        while len(ids) > 1:
            pair = min(pairwise(ids), key=lambda p: table.get(p, 1 << 60))
            if pair not in table:
                break
            ids = _merge(ids, pair, table[pair])
        total += n * len(ids)
    return total


print(f"leading space:  {run(PIECE)} tokens on the held-out slice, of {len(held)} characters")
print(f"trailing space: {run(AFTER)} tokens")
