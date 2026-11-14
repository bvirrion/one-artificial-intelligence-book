import math

from family import model_at
from lab import reasoning as R

model = model_at(1000)  # four-digit sums after 1,000 updates (family.py)
tasks = R.add_tasks(200, 4, seed=7, split="test")
n = 20
texts = R.sample_texts(model, [t.prompt for t in tasks], k=n, temperature=1.0, seed=0)
right = [sum(R.grade_add(t, x) for x in texts[i * n:(i + 1) * n])  # right samples per task
         for i, t in enumerate(tasks)]


def estimator(n, c, k):  # Chen et al.: 1 - C(n - c, k) / C(n, k), unbiased for k <= n
    return 1 - math.comb(n - c, k) / math.comb(n, k)


print(f"sampled replies right: {sum(right) / (n * len(tasks)):.3f}")
for k in (1, 2, 5, 10, 20):
    est = sum(estimator(n, c, k) for c in right) / len(tasks)
    plug = sum(1 - (1 - c / n) ** k for c in right) / len(tasks)
    print(f"k {k:2}  pass@k estimator {est:.3f}  plug-in 1-(1-c/n)^k {plug:.3f}")
