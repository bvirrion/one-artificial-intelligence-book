"""Exercise 6: pass@1 and pass@10 of the checkpoint at 1,000 updates, at three temperatures, 20 samples per task."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from family import model_at  # noqa: E402
from lab import reasoning as R  # noqa: E402

model = model_at(1000)
tasks = R.add_tasks(200, 4, seed=7, split="test")
n = 20
for temp in (0.5, 1.0, 1.5):
    texts = R.sample_texts(model, [t.prompt for t in tasks], k=n, temperature=temp, seed=0)
    c = [sum(R.grade_add(t, x) for x in texts[i * n:(i + 1) * n]) for i, t in enumerate(tasks)]
    at = {k: sum(1 - math.comb(n - ci, k) / math.comb(n, k) for ci in c) / len(tasks) for k in (1, 10)}
    print(f"temperature {temp}  pass@1 {at[1]:.3f}  pass@10 {at[10]:.3f}")
