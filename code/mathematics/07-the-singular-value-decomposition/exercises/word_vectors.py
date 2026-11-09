"""Exercise 8: nearest words in the raw table and in its rank-50 version."""
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
words = re.findall(r"[a-z]+", (ROOT / "data/language-models/one_course_sample.txt").read_text(encoding="utf8").lower())
vocab = [w for w, _ in Counter(words).most_common(2000)]
index = {w: i for i, w in enumerate(vocab)}
column = {w: i for i, w in enumerate(vocab[50:550])}
table = np.zeros((2000, 500))
for i, w in enumerate(words):
    if w in index:
        for ctx in words[max(0, i - 2) : i] + words[i + 1 : i + 3]:
            if ctx in column:
                table[index[w], column[ctx]] += 1
U, S, Vh = np.linalg.svd(table, full_matrices=False)


def nearest(M, word, n=5):
    norms = np.linalg.norm(M, axis=1)
    safe = np.where(norms > 0, norms, np.inf)
    cos = M @ M[index[word]] / (safe * safe[index[word]])
    order = [i for i in np.argsort(-cos) if vocab[i] != word]
    return [vocab[i] for i in order[:n]]


reduced = U[:, :50] * S[:50]
print("share of squares kept at k = 50:", ((S[:50] ** 2).sum() / (S ** 2).sum()).round(3))
for w in ("acid", "energy", "star", "water"):
    print(f"{w:<8} raw {nearest(table, w)}")
    print(f"{'':<8} k50 {nearest(reduced, w)}")
print(f"numbers stored: full {table.size}, k = 50: {50 * (2000 + 500 + 1)}")
