"""Exercise 8: what one result keeps: the configuration of B's run on the tasks suite and the
fields of one record."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evalkit as kit  # noqa: E402

res = kit.evaluate(versions=("B",), suites=("tasks",))["B", "tasks"]
for k, v in res.config.items():
    print(f"config  {k:<9} {v}")
print("record ", ", ".join(res.records[0]))
