"""Exercise 7: the same uplift with each participant doing both arms (a crossover), when
participants differ in skill. Power at 40 participants, against two arms of 40."""
import numpy as np
from lab.evalstats import paired_diff, unpaired_diff
from scipy import stats

N, STUDIES = 40, 2000
rng = np.random.default_rng(7)


def rates(skill, uplift):
    """Success probability: a participant's skill on the logit scale, plus the model's uplift."""
    return stats.logistic.cdf(skill + uplift)


hits = {"two arms": 0, "crossover": 0}
for _ in range(STUDIES):
    skill = rng.normal(-1.1, 1.2, (3, N))
    a = (rng.random(N) < rates(skill[0], 0.0)).astype(float)
    b = (rng.random(N) < rates(skill[1], 0.75)).astype(float)
    hits["two arms"] += unpaired_diff(b, a).p < 0.05
    c = (rng.random(N) < rates(skill[2], 0.0)).astype(float)
    d = (rng.random(N) < rates(skill[2], 0.75)).astype(float)
    hits["crossover"] += paired_diff(d, c).p < 0.05
for name, h in hits.items():
    print(f"{name}: power {h / STUDIES:.3f}")
