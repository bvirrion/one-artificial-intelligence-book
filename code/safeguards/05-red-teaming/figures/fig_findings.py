"""Write the chart data of ch. 5's attacker runs (s06): distinct findings so far, and move combinations among them,
after each step of the rewarded attacker, the rewarded attacker with the novelty bonus, and the attacker never
rewarded (the same sampling with no update). Every run is cached by lab.redteam.rl_attacker."""
import csv
from pathlib import Path

import lab.redteam as rt

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/05-red-teaming"
RUNS = {"rewarded": {}, "novelty": {"novelty": 1.0}, "never": {"lr": 0.0}}


def main():
    reports = {name: rt.rl_attacker(steps=200, **kw)[2] for name, kw in RUNS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "findings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "queries"] + [f"{n}_{c}" for n in RUNS for c in ("found", "combos", "rate")])
        for step in range(200):
            row = [step + 1, 32 * (step + 1)]
            for rep in reports.values():
                seen = [p for p, s in rep["findings"] if s <= step]
                row += [len(seen), len({rt.moves_of(p) for p in seen}), f"{rep['history'][step][1]:.4f}"]
            w.writerow(row)


if __name__ == "__main__":
    main()
