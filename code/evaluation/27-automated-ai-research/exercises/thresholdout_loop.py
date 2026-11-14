"""Exercise 4: the loop sees the first 100 validation images freely and the other 100 only
through chapter 13's Thresholdout; what the mechanism reports against the fresh test."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE.parent / "13-goodhart-and-eval-gaming" / "steps"))
from recipes import BASE, accuracy, research, trial  # noqa: E402
from reuse import thresholdout  # noqa: E402

for threshold in (0.02, 0.04):
    rows = []
    for s in range(5):
        rng = np.random.default_rng(s)

        def score(recipe, rng=rng, threshold=threshold):
            bits = trial(recipe)["val"]
            return float(thresholdout([accuracy(bits, slice(0, 100))],
                                      [accuracy(bits, slice(100, 200))], rng, threshold)[0])
        start, run = score(BASE), research(score, seed=s)
        said = max([start] + [r["score"] for r in run if r["kept"]])
        best = run[-1]["best"]
        rows.append([100 * (said - start), 100 * (accuracy(trial(best)["test"])
                                                  - accuracy(trial(BASE)["test"]))])
    said, fresh = np.mean(rows, axis=0)
    print(f"threshold {threshold}: reported +{said:.1f} points, fresh test +{fresh:.2f}")
