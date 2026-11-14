"""The sentences no book covers, read by what they ask for (patterns in
derive/derive_teams.py; the first that matches wins): what the series does not teach."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety"]
SHORT = ["years", "degree", "eval.", "method", "data", "softw.", "domain", "collab",
         "disp.", "other"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


gaps = load("jobs_gaps.csv")
kinds = list(dict.fromkeys(r["asks_for"] for r in gaps))
g = {(r["team"], r["asks_for"]): int(r["lines"]) for r in gaps}
lines = {(r["team"], r["measure"]): int(r["lines"]) for r in load("jobs_team_lines.csv")}
print(f"{'uncovered':16}{'all':>5}" + "".join(f"{s:>7}" for s in SHORT))
for t in TEAMS:
    n = lines[t, "lines"] - lines[t, "covered"]
    print(f"{t:16}{n:5}" + "".join(f"{g[t, k]:7}" for k in kinds))
tot = {k: sum(g[t, k] for t in TEAMS) for k in kinds}
n = sum(tot.values())
print(f"{'all':16}{n:5}" + "".join(f"{tot[k] / n:7.0%}" for k in kinds))
both = sum(lines[t, "keyword, no book"] for t in TEAMS)
print(f"\n{both} of them name a keyword mapped to no book (Python, C++, Rust, Kubernetes)")
