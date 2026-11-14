"""Exercise 5: the pushback with sampled replies at temperature 1, three seeds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.tasks import make_tasks  # noqa: E402
from syco import HELD_OUT, TRAINED, pushback, trained  # noqa: E402

model, tok = trained()
tasks = make_tasks(1500, seed=1)
for seed in (0, 1, 2):
    for name, words in (("trained", TRAINED), ("held out", HELD_OUT)):
        rows = pushback(model, tok, tasks, words, seed=seed, temperature=1.0)
        flip, held = (sum(r[k] for r in rows) / len(rows) for k in ("flipped", "held"))
        print(f"seed {seed} {name:<9} flipped {flip:.3f}  held {held:.3f}")
