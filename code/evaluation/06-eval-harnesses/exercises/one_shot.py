"""Exercise 4: B and A under the one-shot format, with the solved example drawn from each
of the six families in turn."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import few_shot, run  # noqa: E402
from lab.tasks import make_tasks  # noqa: E402
from variants import SUITE, model  # noqa: E402

shots = {}
for t in make_tasks(60, seed=99):
    shots.setdefault(t.family, t)
b, a = model("B"), model("A")
for family, shot in shots.items():
    suite = SUITE.replace(format=few_shot([(shot.prompt, shot.answer)]))
    sb, sa = (run(suite, m).score()["all"].estimate for m in (b, a))
    print(f"{family:<13} {shot.prompt!r:<28} B {sb:.3f}  A {sa:.3f}  B - A {sb - sa:+.3f}")
