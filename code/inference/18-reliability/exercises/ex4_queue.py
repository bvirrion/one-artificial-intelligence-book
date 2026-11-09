"""Exercise 4: step 5's storm and its 20-s load cut, with three bounds on the queue."""
import runpy
from pathlib import Path

s05 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s05_metastable.py"), run_name="exercise")
for bound in (20, 100, 1000):
    s05["simulate"].__globals__["QUEUE"] = bound
    sent, good, _ = s05["simulate"](cut=(300.0, 320.0))
    ok = [s for s in range(321, 590) if good[s:s + 10].mean() >= 0.9 * s05["RATE"]]
    print(f"queue of {bound:4}: answered in time after the cut {good[330:].mean():4.1f}/s, "
          f"sent {sent[330:].mean():5.1f}/s, recovered {f'{ok[0] - 320} s after the cut' if ok else 'never'}")
