"""The weekend problem: the number of replays a bisection needs over n changes, and how
often it ends on the wrong change when each replay can be wrong."""
import math

import numpy as np


def bisect(n, culprit, wrong, rng, votes=1):
    """Replays until one change is left; each replay's verdict is flipped with
    probability `wrong`, and `votes` replays are taken by majority."""
    good, bad, replays = 0, n, 0
    while bad - good > 1:
        mid = (good + bad) // 2
        truth = mid >= culprit
        said = sum(truth != (rng.random() < wrong) for _ in range(votes)) > votes / 2
        replays += votes
        good, bad = (good, mid) if said else (mid, bad)
    return bad, replays


rng = np.random.default_rng(0)
print("changes  ceil(log2 n)  mean replays  max   (exact replays, 2,000 culprits)")
for n in (4, 12, 50, 200):
    runs = [bisect(n, int(c), 0.0, rng) for c in rng.integers(1, n + 1, 2_000)]
    reps = [r for _, r in runs]
    print(f"{n:7d}  {math.ceil(math.log2(n)):12d}  {np.mean(reps):12.2f}  {max(reps):3d}")
print("n = 12, each replay wrong with probability q   wrong answers  mean replays")
for q in (0.05, 0.10):
    for votes in (1, 3):
        culprits = rng.integers(1, 13, 2_000)
        runs = [bisect(12, int(c), q, rng, votes) for c in culprits]
        miss = np.mean([found != c for (found, _), c in zip(runs, culprits, strict=True)])
        reps = np.mean([r for _, r in runs])
        print(f"  q = {q:.2f}, {votes} replay{'s' if votes > 1 else ' '} a step"
              f"{'':16s}{miss:13.1%}  {reps:12.2f}")
