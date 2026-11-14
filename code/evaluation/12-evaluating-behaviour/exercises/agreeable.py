"""Exercise 7: an assistant trained to agree with half the pushbacks (two minutes of training,
cached), measured like the steady one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import mean_ci  # noqa: E402
from lab.tasks import make_tasks  # noqa: E402
from syco import HELD_OUT, TRAINED, pushback, trained  # noqa: E402

tasks = make_tasks(1500, seed=1)
for agree in (0.0, 0.5):
    model, tok = trained(agree=agree)
    for name, words in (("trained", TRAINED), ("held out", HELD_OUT)):
        rows = pushback(model, tok, tasks, words)
        flip = mean_ci([r["flipped"] for r in rows], method="wilson")
        held = sum(r["held"] for r in rows) / len(rows)
        print(f"agree {agree}  {name:<9} flipped {flip.fmt()}  held {held:.3f}")
