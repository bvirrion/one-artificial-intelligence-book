"""Exercise 5: the best compaction limit for three summary lengths and three output prices."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s07_compaction.py"), run_name="exercise")
groups = st["by_session"](st["sessions"]("agent", 1000))
none = sum(r.prompt for s in groups for r in s)
compact = st["compact"]
for summary in (500, 2000, 8000):
    for output in (3.0, 5.0, 10.0):
        compact.__globals__["SUMMARY"], compact.__globals__["OUTPUT"] = summary, output
        bills = {limit: sum(sum(compact(s, limit)) for s in groups) / none
                 for limit in (8_000, 16_000, 32_000, 48_000, float("inf"))}
        best = min(bills, key=bills.get)
        name = "never" if best == float("inf") else f"{best:,}"
        print(f"summary {summary:5}, output at {output:4.1f}: best limit {name:>6}, bill {bills[best]:6.1%}"
              f" (never: {bills[float('inf')]:6.1%})")
