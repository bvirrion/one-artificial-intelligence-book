"""Chart data: the norm of each word's row against its count, and histograms of random cosines."""
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

words = re.findall(r"[a-z]+", (ROOT / "data/language-models/one_course_sample.txt").read_text(encoding="utf8").lower())
counts = Counter(words)
vocab = [w for w, _ in counts.most_common(2000)]
index = {w: i for i, w in enumerate(vocab)}
column = {w: i for i, w in enumerate(vocab[50:550])}
table = np.zeros((2000, 500))
for t, w in enumerate(words):
    if w in index:
        for c in words[max(0, t - 2) : t] + words[t + 1 : t + 3]:
            if c in column:
                table[index[w], column[c]] += 1
norms = np.linalg.norm(table, axis=1)
with open(OUT / "norm_count.csv", "w", encoding="utf8") as f:
    f.write("count,norm\n")
    for w, n in zip(vocab, norms, strict=True):
        if n > 0:
            f.write(f"{counts[w]},{n:.4f}\n")

rng = np.random.default_rng(1)
edges = np.linspace(-1, 1, 81)
centres = (edges[:-1] + edges[1:]) / 2
hist = {}
for d in (10, 1000):
    a, b = rng.normal(size=(20_000, d)), rng.normal(size=(20_000, d))
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    hist[d] = np.histogram(cos, bins=edges)[0] / len(cos)
    print(d, "std", cos.std(), "peak", centres[np.argmax(hist[d])])
with open(OUT / "random_cosines.csv", "w", encoding="utf8") as f:
    f.write("cos,d10,d1000\n")
    for c, x, y in zip(centres, hist[10], hist[1000], strict=True):
        f.write(f"{c:.3f},{x:.5f},{y:.5f}\n")
