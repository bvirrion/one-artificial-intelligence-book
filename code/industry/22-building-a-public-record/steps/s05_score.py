"""An evidence score per project, its five components shown: tests pass on the clean copy;
every step has its captured output; a step names a seed; an output names the machine; a
README. One point each; the score is their sum, and the components matter more than it."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


runs = {r["chapter"]: r for r in load("record_runs.csv")}
COMPONENTS = {"tests pass": lambda r: runs[r["chapter"]]["status"] == "passed",
              "outputs": lambda r: int(r["outputs"]) >= int(r["steps"]) > 0,
              "seed": lambda r: int(r["steps_with_seed"]) > 0,
              "machine": lambda r: int(r["outputs_naming_machine"]) > 0,
              "README": lambda r: int(r["readme"]) > 0}
rows = load("record_audit.csv")
score = {r["chapter"]: [int(f(r)) for f in COMPONENTS.values()] for r in rows}
print(f"{'component':12}" + "".join(f"{c:>11}" for c in COMPONENTS))
print(f"{'projects':12}" + "".join(f"{sum(s[i] for s in score.values()):11}"
                                  for i in range(len(COMPONENTS))))
dist = Counter(sum(s) for s in score.values())
print("score of 5:", ", ".join(f"{k} points {dist[k]}" for k in sorted(dist, reverse=True)))
best = max(score.values(), key=sum)
missing = [c for i, c in enumerate(COMPONENTS) if not any(s[i] for s in score.values())]
print("best:", sum(best), "points; no project has:", ", ".join(missing) or "none missing")
