import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s09_lags import corpus_ids, mutual_information  # noqa: E402

rng = np.random.default_rng(10)
for n in (300, 1_000, 10_000):
    raw, fixed = [], []
    for _ in range(200):
        a, b = rng.integers(0, 26, n), rng.integers(0, 26, n)
        ka, kb = np.unique(a).size, np.unique(b).size
        kab = np.unique(a * 26 + b).size
        raw.append(mutual_information(a, b, 26))
        fixed.append(raw[-1] - (kab - ka - kb + 1) / (2 * n * np.log(2)))
    print(f"N = {n:>6}: plug-in {np.mean(raw):.4f}   corrected {np.mean(fixed):+.4f} bits")
ids, _, vocab = corpus_ids()
k = len(vocab)
for lag in (10, 50):
    a, b = ids[:-lag], ids[lag:]
    kab, ka, kb = np.unique(a * k + b).size, np.unique(a).size, np.unique(b).size
    raw = mutual_information(a, b, k)
    print(f"lag {lag}: plug-in {raw:.4f}   corrected {raw - (kab - ka - kb + 1) / (2 * a.size * np.log(2)):.4f}")
