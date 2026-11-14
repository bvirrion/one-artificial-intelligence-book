"""Exercise 6: instead of showing the writer its errors, ask again from scratch (a fresh draw of the stand-in)."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
with redirect_stdout(io.StringIO()):
    s05 = runpy.run_path(str(STEPS / "s05_repair.py"), run_name="exercise")
ask, errors_of, ORDERS = s05["ask"], s05["errors_of"], s05["ORDERS"]

if __name__ == "__main__":
    done = []
    for i, o in enumerate(ORDERS):
        for r in range(5):
            text, _ = ask(o, i, seed=r)  # round r is a new first reply, seed r
            if not errors_of(text):
                done.append(r)
                break
        else:
            done.append(None)
    print("resample: valid after 0-4 rounds "
          + " ".join(f"{sum(d is not None and d <= r for d in done) / 1000:.3f}" for r in range(5)))
    repaired = s05["run"](0.6, rounds=4)[0]
    print("repair 0.6: valid after 0-4 rounds "
          + " ".join(f"{sum(d is not None and d <= r for d in repaired) / 1000:.3f}" for r in range(5)))
