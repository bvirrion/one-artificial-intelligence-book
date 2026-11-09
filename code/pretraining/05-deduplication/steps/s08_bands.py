import hashlib
import json
import random

import numpy as np
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
by_url = {p["url"]: p for p in pages}


def shingles(text, k=5):
    """The stable 64-bit hashes of the text's word k-grams, lower-cased, as a NumPy array."""
    w = text.lower().split()
    grams = {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}
    return np.array([int.from_bytes(hashlib.blake2b(g.encode("utf8"), digest_size=8).digest(), "little")
                     for g in grams], dtype=np.uint64)


def jaccard(a, b):
    return len(np.intersect1d(a, b)) / len(np.union1d(a, b))


class Signer:
    """K hash functions ((a x + b) mod 2^64) >> 32, with a odd: the products wrap, and the wrap is the hash."""

    def __init__(self, K, seed=0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(0, 2**64 - 1, size=K, dtype=np.uint64, endpoint=True) | np.uint64(1)
        self.b = rng.integers(0, 2**64 - 1, size=K, dtype=np.uint64, endpoint=True)

    def sign(self, x):
        return ((self.a[:, None] * x[None, :] + self.b[:, None]) >> np.uint64(32)).min(axis=1)


def shares_a_band(x, y, bands, rows):
    """True if the two signatures agree on all rows of at least one band."""
    return bool((x[:bands * rows].reshape(bands, rows) == y[:bands * rows].reshape(bands, rows)).all(axis=1).any())


rng = random.Random(0)
long_pages = [p["text"].split() for p in pages if p["kind"] == "content" and len(p["text"].split()) >= 300]
pairs = []
for _ in range(4000):  # a page and a copy with some of its words replaced: Jaccard anywhere from 0 to 1
    w = rng.choice(long_pages)
    edited = list(w)
    for i in rng.sample(range(len(w)), rng.randint(0, len(w) // 4)):
        edited[i] = f"x{rng.randrange(10**6)}"
    pairs.append((shingles(" ".join(w)), shingles(" ".join(edited))))
signer = Signer(128)
rows = [(jaccard(a, b), signer.sign(a), signer.sign(b)) for a, b in pairs]
print(f"{'Jaccard':>10}{'pairs':>7}" + "".join(f"{f'{b}x{r} seen':>13}{'theory':>8}" for b, r in ((32, 4), (16, 8))))
for low in np.arange(0.0, 1.0, 0.1):
    group = [(j, x, y) for j, x, y in rows if low <= j < low + 0.1]
    line = f"{f'{low:.1f}-{low + 0.1:.1f}':>10}{len(group):7d}"
    for b, r in ((32, 4), (16, 8)):
        seen = np.mean([shares_a_band(x, y, b, r) for _, x, y in group])
        theory = np.mean([1 - (1 - j**r) ** b for j, _, _ in group])
        line += f"{seen:13.3f}{theory:8.3f}"
    print(line)
