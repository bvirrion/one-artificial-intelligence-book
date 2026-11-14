"""Exercise 5: the same training from three initial seeds: when does the second copy's loss
first fall below 2 nats, and where does it end?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from copier import copier  # noqa: E402

print("seed   step below 2 nats   second copy at 4000   first copy at 4000")
for seed in (0, 1, 2):
    _, history = copier(layers=2, steps=4000, seed=seed)
    below = next((s for s, _, c in history if c < 2.0), None)
    print(f"{seed:4d}   {below!s:>17}   {history[-1][2]:19.2f}   {history[-1][1]:18.2f}")
