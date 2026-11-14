"""Each team's profile: the share of its postings whose qualifications name each keyword of
data/industry/keyword_books.csv; teams as listing 2 assigns them."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


kw = load("jobs_team_keywords.csv")
size = {r["team"]: int(r["team_postings"]) for r in kw}
share = {(r["team"], r["keyword"]): int(r["postings"]) / size[r["team"]] for r in kw}
for t in TEAMS:
    top = sorted((k for (u, k) in share if u == t), key=lambda k: (-share[t, k], k))[:4]
    print(f"{t} ({size[t]} postings)")
    print("  " + ", ".join(f"{k} {share[t, k]:.0%}" for k in top))
print()
keys = {"RL": "reinforcement learning", "pretrain": "pretraining", "data": "data pipelines",
        "accel": "accelerators", "evals": "evaluation", "safety": "safety"}
print(f"{'':16}" + "".join(f"{k:>9}" for k in keys))
for t in TEAMS:
    print(f"{t:16}" + "".join(f"{share.get((t, k), 0):9.0%}" for k in keys.values()))
