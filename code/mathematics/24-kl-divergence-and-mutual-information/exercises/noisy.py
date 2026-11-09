import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s09_lags import corpus_ids, mutual_information  # noqa: E402

ids, _, vocab = corpus_ids()
k = len(vocab)
rng = np.random.default_rng(8)
previous, following = ids[:-1], ids[1:]
for eps in (0.0, 0.1, 0.3, 0.6, 1.0):
    hit = rng.random(following.size) < eps
    noisy = np.where(hit, rng.integers(0, k, following.size), following)
    twice = np.where(rng.random(following.size) < eps, rng.integers(0, k, following.size), noisy)
    print(f"eps = {eps:.1f}: I(X; Y) = {mutual_information(previous, following, k):.4f}   "
          f"I(X; Z) = {mutual_information(previous, noisy, k):.4f}   "
          f"I(X; W) = {mutual_information(previous, twice, k):.4f}")
