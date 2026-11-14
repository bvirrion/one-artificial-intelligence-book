"""Exercise 2: the reactive agent's memory against the task's length, with no mistakes."""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
with contextlib.redirect_stdout(io.StringIO()):
    from s03_reactive import reactive  # noqa: E402
from world import World  # noqa: E402

for window in (10, 20, 40):
    longest = max(3 * k + 2 for k in range(1, 20)
                  if reactive(World(k, seed=0), 3 * (3 * k + 2), window)[0])
    print(f"memory {window:2} steps: the longest task done is {longest} steps")
