"""Chapter 14's four ranks, healthy, then with rank 2 made 30 per cent slower: what each step costs the whole run."""
import statistics

from faulty import run

for name, faults in (("all healthy", {}), ("rank 2 slow", {"slow": 2})):
    logs, _ = run(29790, **faults)
    steps = [c + w for c, w in zip(logs[0]["compute"], logs[0]["wait"], strict=True)]
    print(f"{name:12} step {statistics.median(steps) * 1000:4.1f} ms (median), 400 steps in {sum(steps):.2f} s")
