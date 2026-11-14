"""Harmful calls approved against the approver's patience, for the two policies of s09 that
ask: every call but reads, and only what the work does not need (as in s09)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from traffic import POLICIES, days  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fatigue.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patience", "all", "rest"])
        for patience in (25, 50, 75, 100, 150, 250, 500, 1000, 2000):
            row = [patience]
            for name in ("ask all", "ask the rest"):
                _, harm = days(POLICIES[name](), patience)
                row.append(sum(h[1] for k, h in harm.items() if k != "code"))
            w.writerow(row)
