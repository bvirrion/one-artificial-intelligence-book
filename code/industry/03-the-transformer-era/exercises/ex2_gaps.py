"""Exercise 2: months from the transformer paper, and from the chain-of-thought paper, to the
rows of releases.csv built on each: median and range."""
import statistics
from datetime import date

from common import step

s = step("s02_gaps.py")
rows, by = s["rows"], s["by_item"]
for source in ("Transformer", "chain of thought"):
    gaps = [(date.fromisoformat(r["date"]) - date.fromisoformat(by[source]["date"])).days / 30.44
            for r in rows if r["builds_on"] == source]
    print(f"after {source}: {len(gaps)} rows, median {statistics.median(gaps):.1f} months, "
          f"range {min(gaps):.1f} to {max(gaps):.1f}")
