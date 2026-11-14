import random

import numpy as np
from describe import replies
from judges import judge

test = replies(1000, seed=2)
judged = np.array(judge("point")([w for w, *_ in test], [r for _, r, _ in test])) > 0.5
truth_all = np.array([g == 3 for *_, g in test])
audit = np.array(random.Random(0).sample(range(1000), 200))


def corrected(judged, j, truth):
    """The judge's score with its measured error rates undone."""
    sens, spec = j[truth].mean(), (~j[~truth]).mean()
    return (judged.mean() + spec - 1) / (sens + spec - 1)


j, truth = judged[audit], truth_all[audit]
estimate = corrected(judged, j, truth)
rng, draws = np.random.default_rng(0), []
for _ in range(2000):  # resample the run and the audit
    a, b = rng.integers(0, 1000, 1000), rng.integers(0, 200, 200)
    draws.append(corrected(judged[a], j[b], truth[b]))
low, high = np.percentile(draws, [2.5, 97.5])
half = 1.96 * (judged.mean() * (1 - judged.mean()) / 1000) ** 0.5  # the grader trusted
print(f"judge's score    {judged.mean():.3f} [{judged.mean() - half:.3f}, "
      f"{judged.mean() + half:.3f}]  (replies resampled, the grader trusted)")
print(f"corrected score  {estimate:.3f} [{low:.3f}, {high:.3f}]")
print(f"truth of the run {truth_all.mean():.3f}  (known here only)")
