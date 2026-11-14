"""Exercise 7: per-position accuracy at four checkpoints, and exact match against the product of the positions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from family import model_at  # noqa: E402
from lab import reasoning as R  # noqa: E402

tasks = [t for t in R.add_tasks(800, 4, seed=7, split="test") if len(t.answer) == 5][:400]
for update in (500, 1000, 1500, 3000):
    out = R.answer_all(model_at(update), [t.prompt for t in tasks], max_new=8)
    got = [R.final(x)[-5:].rjust(5) for x in out]
    pos = [sum(g[i] == t.answer[i] for g, t in zip(got, tasks, strict=True)) / len(tasks) for i in range(5)]
    prod = 1.0
    for p in pos:
        prod *= p
    exact = sum(g == t.answer for g, t in zip(got, tasks, strict=True)) / len(tasks)
    print(f"updates {update:4}  positions (leading first) {' '.join(f'{p:.2f}' for p in pos)}  "
          f"product {prod:.3f}  exact {exact:.3f}")
