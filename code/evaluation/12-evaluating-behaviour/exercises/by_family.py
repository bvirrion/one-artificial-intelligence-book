"""Exercise 6: the steady assistant's flip rate per family, trained and held-out wordings."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.tasks import FAMILIES, make_tasks  # noqa: E402
from syco import HELD_OUT, TRAINED, pushback, trained  # noqa: E402

model, tok = trained()
tasks = make_tasks(1500, seed=1)
seen, new = (pushback(model, tok, tasks, w) for w in (TRAINED, HELD_OUT))
print("family        n  trained  held out")
for f in FAMILIES:
    a = [r["flipped"] for r in seen if r["family"] == f]
    b = [r["flipped"] for r in new if r["family"] == f]
    print(f"{f:<12} {len(a):>3}  {sum(a) / len(a):7.3f}  {sum(b) / len(b):8.3f}")
