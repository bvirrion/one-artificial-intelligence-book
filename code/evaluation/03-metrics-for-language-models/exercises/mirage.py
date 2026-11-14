"""Weekend problem: per-digit accuracy p, the answer length L, p^L, and observed exact match at every checkpoint."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from family import CHECKPOINTS, digit_share, model_at  # noqa: E402
from lab import reasoning as R  # noqa: E402

tasks = R.add_tasks(400, 4, seed=7, split="test")
L = sum(len(t.answer) for t in tasks) / len(tasks)
print(f"L = {L:.3f} digits on average; {sum(len(t.answer) == 5 for t in tasks)} of 400 sums have 5")
first = None
for update in CHECKPOINTS:
    out = R.answer_all(model_at(update), [t.prompt for t in tasks], max_new=8)
    em = sum(map(R.grade_add, tasks, out)) / len(tasks)
    p = sum(map(digit_share, out, [t.answer for t in tasks])) / len(tasks)
    if first is None and em >= 0.1:
        first = (update, p, em)
    if update in (100, 300, 500, 600, 700, 1000, 2000, 3000):
        print(f"updates {update:4}  p {p:.3f}  p^L {p ** L:.3f}  exact {em:.3f}")
print(f"first checkpoint with exact >= 0.1: {first[0]} updates, p {first[1]:.3f}, exact {first[2]:.3f}")
print(f"p needed for p^L = 0.1: {0.1 ** (1 / L):.3f}; for 0.5: {0.5 ** (1 / L):.3f}")
