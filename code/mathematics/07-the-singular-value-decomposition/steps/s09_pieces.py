"""The table of chapter 2 as a sum of simple pieces."""
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
words = re.findall(r"[a-z]+", (ROOT / "data/language-models/one_course_sample.txt").read_text(encoding="utf8").lower())
vocab = [w for w, _ in Counter(words).most_common(2000)]
index = {w: i for i, w in enumerate(vocab)}
column = {w: i for i, w in enumerate(vocab[50:550])}
table = np.zeros((2000, 500))
for t, w in enumerate(words):
    if w in index:
        for c in words[max(0, t - 2) : t] + words[t + 1 : t + 3]:
            if c in column:
                table[index[w], column[c]] += 1

U, S, Vh = np.linalg.svd(table, full_matrices=False)
print("table:", table.shape, " largest singular values:", S[:4].round(1))
print("norm of the table:", np.sqrt((table ** 2).sum()).round(1))
print("root of the sum of squares of S:", np.sqrt((S ** 2).sum()).round(1))
for k in (1, 2, 5, 10, 50, 100, 200, 500):
    approx = (U[:, :k] * S[:k]) @ Vh[:k]
    error = np.sqrt(((table - approx) ** 2).sum())
    tail = np.sqrt((S[k:] ** 2).sum())
    print(f"k = {k:>3}: error {error:>8.1f}, tail of S {tail:>8.1f}, share kept {1 - error ** 2 / (S ** 2).sum():.3f}")
