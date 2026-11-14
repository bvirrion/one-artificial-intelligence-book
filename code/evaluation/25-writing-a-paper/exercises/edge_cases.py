"""Exercise 2: what the number checker counts in a few awkward strings."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from numcheck import numbers  # noqa: E402

CASES = [r"4-digit sums", r"Table~2", r"\citet{wei2022} and \cref{tab:2}", r"a rate of 1e-3",
         r"90\% of them", r"$-0.155$ to $+0.134$", r"widths 16--64", r"\section{Results 2}",
         r"10,000 sums, 3.5 points", r"% 0.42 in a comment"]
for case in CASES:
    found = numbers(case, {})
    print(f"{case:<36}" + (", ".join(n.text + ("%" if n.percent else "") for n in found)
                           or "(none)"))
