"""Exercise 4: s05's measured share of valid replies against 1 - c - (1 - v - c)(1 - f)^r."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
with redirect_stdout(io.StringIO()):
    s05 = runpy.run_path(str(STEPS / "s05_repair.py"), run_name="exercise")

if __name__ == "__main__":
    for fix in (0.3, 0.6, 0.9):
        done = s05["run"](fix, rounds=8)[0]
        v, c = sum(d == 0 for d in done) / 1000, sum(o["status"] == "cancelled" for o in s05["ORDERS"]) / 1000
        measured = [sum(d is not None and d <= r for d in done) / 1000 for r in range(9)]
        predicted = [1 - c - (1 - v - c) * (1 - fix) ** r for r in range(9)]
        print(f"fix {fix}: v {v}, c {c}")
        print("  measured  " + " ".join(f"{m:.4f}" for m in measured))
        print("  predicted " + " ".join(f"{p:.4f}" for p in predicted))
