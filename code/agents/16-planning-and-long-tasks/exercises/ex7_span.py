"""Exercise 7: how often to check, as the error rate changes: s10's checks every k steps,
with a return to the last verified state; 41 steps, budget 400, 100 runs a cell."""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
with contextlib.redirect_stdout(io.StringIO()):
    from s10_backtrack import attempt  # noqa: E402
from world import World  # noqa: E402

for error in (0.01, 0.05, 0.1):
    cells = []
    for every in (2, 5, 10, 20):
        runs = [attempt(World(13, seed=s, error=error), every, 400) for s in range(100)]
        cells.append(f"{every}: {sum(u for _, u in runs) / 100:5.1f}")
    print(f"error {error:4}  steps a run, checking every " + "  ".join(cells))
