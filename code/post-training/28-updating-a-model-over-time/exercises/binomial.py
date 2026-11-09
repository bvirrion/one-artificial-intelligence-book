"""Exercise 3: the spread of a family score on 100 prompts, from the binomial, against the seed-to-seed floor."""
from itertools import combinations

from lab.behaviour import family_scores
from lab.sft import cached
from lab.tasks import FAMILIES

v1 = [family_scores(cached("lab.behaviour:version_one_trial", seed=s)["v1"]) for s in (1, 2, 3, 4, 5)]
for f in FAMILIES:
    p = sum(t[f] for t in v1) / 5
    sd = (p * (1 - p) / 100) ** 0.5
    floor = max(abs(a[f] - b[f]) for a, b in combinations(v1, 2))
    print(f"{f:<14} mean {p:.2f}  binomial sd {sd:.3f}  sd of a difference {sd * 2 ** 0.5:.3f}  seed floor {floor:.2f}")
