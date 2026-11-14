"""Exercise 7: R2's verdict for margins from 0.05 to 0.60, for the registered edit distance
and for edit distance in 3-digit tokens; the smallest margin at which each passes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grading import resample, share, tost  # noqa: E402
from sizes import columns, curve  # noqa: E402

for unit in (1, 3):
    draws = [x - 0.25 for x in resample(lambda c: share(curve(c)), columns("edit", unit=unit),
                                        n=1000)]
    passes = [m / 100 for m in range(5, 61, 5) if tost(draws, m / 100)[2]]
    print(f"{unit}-digit tokens: passes at margins {passes or 'none'}; smallest "
          f"{min(passes) if passes else 'above 0.60'}")
