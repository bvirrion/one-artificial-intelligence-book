"""Exercise 5: the jump shares' 90% intervals when the bootstrap resamples the three seeds of
each width as well as the 400 sums, against sums alone; and R1, R2 under each."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grading import interval, resample, share, verdict  # noqa: E402
from sizes import SEEDS, WIDTHS, columns, curve, scores  # noqa: E402


def both(metric, n=1000, seed=0):
    """Bootstrap draws resampling seeds within each width, then sums, paired over widths."""
    runs = {(d, s): scores(metric, d, s) for d in WIDTHS for s in SEEDS}
    rng, out = random.Random(seed), []
    for _ in range(n):
        pick = [rng.randrange(400) for _ in range(400)]
        ys = []
        for d in WIDTHS:
            chosen = [rng.choice(SEEDS) for _ in SEEDS]
            ys.append(sum(runs[d, s][i] for s in chosen for i in pick) / (3 * 400))
        out.append(share(ys))
    return sorted(out)


draws = {}
for metric in ("exact", "edit"):
    sums = resample(lambda c: share(curve(c)), columns(metric), n=1000)
    draws[metric] = both(metric)
    (a, b), (c, d) = interval(sums), interval(draws[metric])
    print(f"{metric:<6}sums only [{a:.2f}, {b:.2f}]   seeds and sums [{c:.2f}, {d:.2f}]")
r1, r2, said = verdict(draws["exact"], draws["edit"])
print(f"with seeds resampled: R1 {r1}, R2 {r2}, claim A {said}")
