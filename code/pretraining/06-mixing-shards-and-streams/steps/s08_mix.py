import json
from collections import Counter

import numpy as np
from lab.runcache import cache_dir

ROOT = cache_dir() / "pretraining-06" / "shards"
T = 64
shards = json.loads((ROOT / "manifest.json").read_text())["shards"]
sizes = Counter()
for s in shards:
    sizes[s["domain"]] += s["tokens"]
books = sum(n for d, n in sizes.items() if d != "code")
WEIGHTS = {d: 0.9 * n / books for d, n in sizes.items() if d != "code"} | {"code": 0.1}  # code up-weighted


def domain_windows(domain, seed):
    """One pass over a domain: its shards in a random order, each cut into windows of T + 1 tokens."""
    files = [s["file"] for s in shards if s["domain"] == domain]
    for i in np.random.default_rng(seed).permutation(len(files)):
        m = np.memmap(ROOT / files[i], dtype=np.uint16, mode="r")
        for offset in range(0, len(m) - T - 1, T):
            yield np.array(m[offset:offset + T + 1])


def mixture(weights, seed=0):
    """Pick a domain by its weight for each window. A domain that runs out is dropped; the rest share its weight."""
    rng = np.random.default_rng(seed)
    streams = {d: domain_windows(d, [seed, k]) for k, d in enumerate(weights)}
    while streams:
        names = list(streams)
        p = np.array([weights[d] for d in names])
        d = names[rng.choice(len(names), p=p / p.sum())]
        try:
            yield d, next(streams[d])
        except StopIteration:
            del streams[d]


print("weights:", {d: round(w, 3) for d, w in WEIGHTS.items()})
print(f"code: {sizes['code']:,} tokens, {sizes['code'] / sum(sizes.values()):.1%} of the corpus, weight 0.1")
stream = mixture(WEIGHTS)
print(f"{'windows':>15}" + "".join(f"{d:>10}" for d in WEIGHTS))
for block in range(8):  # 32,000 windows: what 2,000 steps of 16 read
    seen = Counter(next(stream)[0] for _ in range(4000))
    print(f"{block * 4000:6,d}-{block * 4000 + 3999:6,d}" + "".join(f"{seen[d] / 4000:10.3f}" for d in WEIGHTS))
