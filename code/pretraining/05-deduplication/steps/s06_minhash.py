import hashlib
import json
import math

from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
by_url = {p["url"]: p for p in pages}


def shingles(text, k=5):
    """The set of the text's word k-grams, lower-cased."""
    w = text.lower().split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def h(shingle, seed):
    """One hash function per seed: BLAKE2b keyed by the seed, read as a 64-bit integer."""
    key = seed.to_bytes(8, "little")
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf8"), digest_size=8, key=key).digest(), "little")


def min_hash(s, seed):
    """The smallest value of one hash function over a set."""
    return min(h(g, seed) for g in s)


pairs = []
for kind in ("exact", "normalised", "near", "chain"):
    pairs += [(kind, p, by_url[p["dup_of"]]) for p in pages if p["dup_kind"] == kind and p["dup_of"] in by_url][:2]
print(f"{'pair':<12}{'Jaccard':>8}{'equal minima, 1,000 hashes':>28}{'standard error':>16}")
for kind, x, y in pairs:
    a, b = shingles(x["text"]), shingles(y["text"])
    j = jaccard(a, b)
    agree = sum(min_hash(a, seed) == min_hash(b, seed) for seed in range(1000)) / 1000
    print(f"{kind:<12}{j:8.3f}{agree:28.3f}{math.sqrt(j * (1 - j) / 1000):16.3f}")
