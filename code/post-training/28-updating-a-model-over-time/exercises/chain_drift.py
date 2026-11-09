"""Exercise 7: five versions in a row, each adding a family with 20 % rehearsal: every family's score by version,
mean of three seeds, and the rehearsal examples each family gets in each update."""
import math

from lab.behaviour import NEW_FAMILIES, family_scores
from lab.sft import cached

chains = [cached("lab.behaviour:chain_trial", seed=s) for s in (1, 2, 3)]
print(f"{'version':<8}{'old six':>8}" + "".join(f"{f[:11]:>13}" for f in NEW_FAMILIES) + f"{'rehearsal each':>16}")
for i in range(1, 6):
    sc = [family_scores(c[f"v{i}"]) for c in chains]
    k = round(0.2 * 1000 / 0.8)
    per = math.ceil(k / (6 + i - 2)) if i > 1 else 0
    print(f"v{i:<7}{sum(x['old'] for x in sc) / 3:>8.2f}" + "".join(f"{sum(x[f] for x in sc) / 3:>13.2f}"
                                                                for f in NEW_FAMILIES) + f"{per:>16}")
