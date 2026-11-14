import numpy as np
from lab.assistant import assistant
from lab.evalstats import permutation_test
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")  # chapter 1's two versions
b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))  # 200 tasks per family
sa, sb = (np.array(list(run(suite, m).per_item().values())) for m in (a, b))
d = sb - sa
rng = np.random.default_rng(0)
flips = rng.choice((-1.0, 1.0), size=(10_000, len(d)))  # swap each task's two scores, or not
null = (flips * d).mean(axis=1)
print(f"observed B - A {d.mean():+.4f}")
low, mid, high = np.quantile(null, [0.025, 0.5, 0.975])
print(f"null quantiles 2.5 / 50 / 97.5 %: {low:+.4f} {mid:+.4f} {high:+.4f}")
share = np.mean(np.abs(null) >= abs(d.mean()))
print(f"share of the null at least as far from 0: {share:.4f}")
print(f"permutation_test p {permutation_test(sb, sa, n=10_000, seed=0):.4f}")
