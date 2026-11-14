"""Exercise 3: a deferral rule that knows when ASSISTANT-S is wrong, the best any rule can do."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cascade import answers, cascade, single  # noqa: E402
from lab.tasks import grade_task  # noqa: E402
from traffic import traffic  # noqa: E402

tasks = traffic(3000, seed=1)
small, big = answers(tasks)
right = {t.prompt: grade_task(t, small[t.prompt]["text"]) for t in tasks}
for t in tasks:
    small[t.prompt]["oracle"] = float(right[t.prompt])
acc, cost, deferred = cascade(tasks, small, big, lambda a: a["oracle"], 0.5)
print(f"ASSISTANT alone:  right {single(tasks, big)[0]:.3f}, ${single(tasks, big)[1]:.2f}")
print(f"oracle cascade:   right {acc:.3f}, ${cost:.2f}, deferred {deferred:.3f}")
both = sum(right[t.prompt] or grade_task(t, big[t.prompt]["text"]) for t in tasks) / len(tasks)
print(f"right by either model: {both:.3f}")
