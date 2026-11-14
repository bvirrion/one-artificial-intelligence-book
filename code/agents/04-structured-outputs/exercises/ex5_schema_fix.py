"""Exercise 5: the schema, not the writer, was wrong: add "cancelled" to the status enum and repair again."""
import copy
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
    written, fixed = copy.deepcopy(s05["SCHEMA"]), copy.deepcopy(s05["SCHEMA"])
    fixed["properties"]["status"]["enum"].append("cancelled")
    for label, schema in (("as written", written), ("with cancelled", fixed)):
        s05["SCHEMA"].clear()
        s05["SCHEMA"].update(schema)  # run() reads the module's SCHEMA
        done = s05["run"](0.6, rounds=4)[0]
        print(f"{label:15} valid after 0-4 rounds "
              + " ".join(f"{sum(d is not None and d <= r for d in done) / 1000:.3f}" for r in range(5)))
