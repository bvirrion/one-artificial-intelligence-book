"""Exercise 5: the tasks suite at temperature 0.7, seeds 0 to 4, for B and for A's recording;
then a greedy result compared with a sampled one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evalkit as kit  # noqa: E402
from lab import harness as h  # noqa: E402

suite = kit.load("tasks")
hot = suite.replace(decoding=h.Decoding(max_new=12, temperature=0.7))
for v in ("B", "A"):
    runs = [h.run(hot, kit.adapter(v, "tasks"), seeds=(s,)) for s in range(5)]
    print(f"{v}  t=0.7 by seed " + " ".join(f"{r.score()['all'].estimate:.3f}" for r in runs))
greedy = kit.run(suite, kit.adapter("B", "tasks"))
try:
    kit.compare(greedy, kit.run(hot, kit.adapter("B", "tasks")))
except ValueError as e:
    print(str(e)[:80])
