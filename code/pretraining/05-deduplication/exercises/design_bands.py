"""Exercise 7: choose bands and rows for a budget of 256 hashes: recall at 0.8, candidates at 0.5, and the crawl."""
import json

import numpy as np
from lab.dedup import Signer, candidates, s_curve, shingles
from lab.runcache import cache_dir

designs = [(b, r) for r in range(1, 33) for b in range(1, 257) if b * r <= 256 and s_curve(0.8, b, r) >= 0.99]
best = [min((d for d in designs if d[1] == r), default=None) for r in range(2, 13, 2)]  # fewest bands per row count
best = [d for d in best if d] + [(32, 4)]
pages = [json.loads(line) for line in open(cache_dir() / "pretraining-05" / "pages.jsonl", encoding="utf8")]
signer = Signer(256)
sig = np.stack([signer.sign(shingles(p["text"])) for p in pages if p["text"]])
print(f"{len(designs)} designs of at most 256 hashes catch a pair at 0.8 with probability >= 0.99")
print(f"{'bands x rows':>12}{'hashes':>8}{'P(0.8)':>9}{'P(0.5)':>9}{'P(0.3)':>9}{'candidates':>12}")
for b, r in best:
    n = len(candidates(sig, b, r))
    p = [s_curve(s, b, r) for s in (0.8, 0.5, 0.3)]
    print(f"{f'{b} x {r}':>12}{b * r:8d}{p[0]:9.4f}{p[1]:9.4f}{p[2]:9.4f}{n:12d}")
