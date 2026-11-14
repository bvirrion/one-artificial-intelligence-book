import math

from family import model_at
from lab import reasoning as R

model = model_at(1000)
tasks = R.add_tasks(200, 4, seed=7, split="test")
n = 20
texts = R.sample_texts(model, [t.prompt for t in tasks], k=n, temperature=1.0, seed=0)
right = [[R.grade_add(t, x) for x in texts[i * n:(i + 1) * n]] for i, t in enumerate(tasks)]


def estimator(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


k = 5
best = sum(estimator(n, sum(r), k) for r in right) / len(tasks)  # all 20 samples
print(f"pass@5 from all 20 samples: {best:.3f}")
for m in (5, 10):  # a cheaper run: m samples per task, n / m disjoint runs
    est = [sum(estimator(m, sum(r[s:s + m]), k) for r in right) / len(tasks)
           for s in range(0, n, m)]
    plug = [sum(1 - (1 - sum(r[s:s + m]) / m) ** k for r in right) / len(tasks)
            for s in range(0, n, m)]
    e, p = sum(est) / len(est), sum(plug) / len(plug)
    print(f"{m:2} samples per task: estimator {e:.3f}  plug-in {p:.3f}  "
          f"(mean over {len(est)} disjoint runs)")
