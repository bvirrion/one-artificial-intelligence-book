import json
import time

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


sets = [shingles(p["text"]) for p in pages if p["text"]]
print(f"{len(sets)} non-empty pages, {sum(map(len, sets)) / len(sets):.0f} shingles each on average")
print(f"{'pages':>6}{'pairs':>12}{'seconds':>9}{'per pair (us)':>15}{'pairs >= 0.8':>14}")
for n in (250, 500, 1000, 2000):
    start = time.perf_counter()
    close = sum(jaccard(sets[i], sets[j]) >= 0.8 for i in range(n) for j in range(i + 1, n))
    seconds = time.perf_counter() - start
    pairs = n * (n - 1) // 2
    print(f"{n:6d}{pairs:12,d}{seconds:9.2f}{seconds / pairs * 1e6:15.2f}{close:14d}")
per_pair = seconds / pairs
for n in (len(sets), 1_000_000, 1_000_000_000):
    hours = n * (n - 1) / 2 * per_pair / 3600
    print(f"all pairs of {n:>13,} pages at this rate: {hours:12,.2f} hours, {hours / 24 / 365:12,.4g} years")
