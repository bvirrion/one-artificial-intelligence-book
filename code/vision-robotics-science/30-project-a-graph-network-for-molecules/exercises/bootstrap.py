"""Exercise 4: the paired interval of seed 0 on the scaffold split, resampling molecules and
resampling whole scaffold groups. Molecules that share a ring system share their errors."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import qm9  # noqa: E402
import runs  # noqa: E402
from accept import paired_interval  # noqa: E402

mols = qm9.load()
test = qm9.split("scaffold")[2]
diff = runs.errors(runs.baseline("scaffold"), "scaffold") - \
    runs.errors(runs.network("scaffold", 0), "scaffold")
mean, low, high = paired_interval(diff, np.zeros_like(diff))
print(f"by molecule: {mean:+.3f}, interval {low:+.3f} to {high:+.3f}")
names = [qm9.scaffold(mols[i]) for i in test]
groups = {}
for k, name in enumerate(names):
    groups.setdefault(name, []).append(k)
members = list(groups.values())
rng = np.random.default_rng(0)
means = []
for _ in range(2000):
    pick = rng.integers(0, len(members), len(members))
    rows = np.concatenate([members[j] for j in pick])
    means.append(diff[rows].mean())
low, high = np.quantile(means, [0.025, 0.975])
print(f"by scaffold group ({len(members)} groups): interval {low:+.3f} to {high:+.3f}")
