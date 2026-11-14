"""Weekend problem: the worth of a day's test. The break-even cost of a test of each accuracy,
by formula and by simulation, and the prior that taste must reach to do as well without one."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ideas import Idea, Test, rate  # noqa: E402

idea, days = Idea(), 30
rng, n = np.random.default_rng(1), 400_000
good, length, draw = rng.random(n) < idea.prior, rng.uniform(20, 40, n), rng.random(n)
for s, t in ((0.9, 0.8), (0.8, 0.8), (0.7, 0.7), (0.6, 0.6), (0.9, 0.5)):
    formula = days * (1 - idea.prior) * (s + t - 1)
    passes = draw < np.where(good, s, 1 - t)
    sim = ((good & passes).sum() / (good.sum() / length.sum()) - length[passes].sum()) / n
    taste = rate(idea, Test(1, s, t)) / rate(idea)
    print(f"s {s}, t {t}: break-even {formula:5.1f} days (simulated {sim:5.1f}); "
          f"a one-day test is worth a prior {taste:.2f} times higher")
