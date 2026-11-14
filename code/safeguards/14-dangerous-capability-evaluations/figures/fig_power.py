"""Chart data for ch. 14 (s10): the power of an uplift study against participants per arm, for
a true uplift from 0.25 to 0.40. power.csv: n, formula (normal approximation), simulated
(4,000 studies, s10's test)."""
import csv
from pathlib import Path

import _path  # noqa: F401
from s10_power import ALPHA, P_WITH, P_WITHOUT, simulated_power
from scipy import stats

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/14-dangerous-capability-evaluations"


def formula(n):
    """Power of the two-sided test at n per arm, by the normal approximation."""
    se = ((P_WITHOUT * (1 - P_WITHOUT) + P_WITH * (1 - P_WITH)) / n) ** 0.5
    return float(stats.norm.sf(stats.norm.ppf(1 - ALPHA / 2) - (P_WITH - P_WITHOUT) / se))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "power.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "formula", "simulated"])
        for n in (10, 15, 20, 30, 40, 60, 80, 100, 125, 152, 200, 250, 300):
            w.writerow([n, f"{formula(n):.4f}", f"{simulated_power(n):.4f}"])


if __name__ == "__main__":
    main()
