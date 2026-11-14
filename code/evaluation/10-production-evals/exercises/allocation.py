"""Exercise 7: three ways to spend 360 reviews on the week's traffic: in proportion to traffic,
equal per family, and Neyman's (in proportion to share x spread). The spread of the overall
estimate of B's score and the worst family's interval width, over 300 draws."""
import random
import sys
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from traffic import FAMILIES, serve, week  # noqa: E402

convs = week()
right = [float(r.strip() == c.answer) for r, c in zip(serve("B", convs), convs, strict=True)]
groups = {f: [i for i, c in enumerate(convs) if c.family == f] for f in FAMILIES}
share = {f: len(g) / len(convs) for f, g in groups.items()}
sd = {f: pstdev(right[i] for i in g) for f, g in groups.items()}
plans = {"proportional": share, "equal": {f: 1 / 6 for f in FAMILIES},
         "Neyman": {f: share[f] * sd[f] / sum(share[g] * sd[g] for g in FAMILIES)
                    for f in FAMILIES}}
truth, rng = mean(right), random.Random(0)
for name, w in plans.items():
    n = {f: max(2, round(360 * w[f])) for f in FAMILIES}
    est = [sum(share[f] * mean(right[i] for i in rng.sample(groups[f], n[f])) for f in FAMILIES)
           for _ in range(300)]
    worst = max(2 * 1.96 * sd[f] / n[f] ** 0.5 for f in FAMILIES)
    print(f"{name:<12} per family {[n[f] for f in FAMILIES]}  overall spread "
          f"{mean((e - truth) ** 2 for e in est) ** 0.5:.4f}  widest family {worst:.3f}")
