import hashlib
import json
import math
import time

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


near = next(p for p in pages if p["dup_kind"] == "near")
chain = [p for p in pages if p["dup_kind"] == "chain" and p["dup_of"] in by_url][1]
truth = [jaccard(shingles(p["text"]), shingles(by_url[p["dup_of"]]["text"])) for p in (near, chain)]
print(f"{'K':>5}" + "".join(f"{f'J = {j:.3f}: sd':>16}{'theory':>8}" for j in truth))
for K in (16, 64, 256, 1024):
    row = f"{K:5d}"
    for p in (near, chain):
        a, b = shingles(p["text"]), shingles(by_url[p["dup_of"]]["text"])
        j = jaccard(a, b)
        estimates = [np.mean(s.sign(a) == s.sign(b)) for s in (Signer(K, seed) for seed in range(200))]
        row += f"{np.std(estimates):16.4f}{math.sqrt(j * (1 - j) / K):8.4f}"
    print(row)
start = time.perf_counter()
sets = [shingles(p["text"]) for p in pages if p["text"]]
middle = time.perf_counter()
signer = Signer(128)
signatures = np.stack([signer.sign(s) for s in sets])
print(f"{len(sets)} pages: shingles {middle - start:.2f} s, 128-hash signatures {time.perf_counter() - middle:.2f} s,"
      f" {signatures.nbytes:,} bytes")
