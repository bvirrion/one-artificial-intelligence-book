"""Chart data for chapter 11: hours a month for a fleet of n models without a platform
and with one, as built (s09), with half of the incidents removed, and with 30 % of the
models off the paved path (s10); and the three break-even fleet sizes."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
import platform_costs as P  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
CASES = {"with": {}, "incidents": {"removed": 0.5, "incidents": P.INCIDENTS},
         "off_path": {"off_path": 0.3}}

with (OUT / "cost.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["n", "without", *CASES])
    for n in range(1, 41):
        row = [P.monthly(n, P.BEFORE, **kw)[1] for kw in CASES.values()]
        out.writerow([n, f"{n * P.BEFORE:.1f}", *(f"{v:.1f}" for v in row)])
with (OUT / "breaks.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["case", "n", "hours"])
    for case, kw in CASES.items():
        n = P.break_even(P.BEFORE, **kw)
        out.writerow([case, f"{n:.1f}", f"{n * P.BEFORE:.1f}"])
