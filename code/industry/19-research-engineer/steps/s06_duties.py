"""The daily work, as the duties describe it: the share of each team's postings whose
duties use each verb (patterns in derive/derive_teams.py, written not to match nouns)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


d = load("jobs_duties.csv")
verbs = list(dict.fromkeys(r["verb"] for r in d))
share = {(r["team"], r["verb"]): int(r["postings"]) / int(r["team_postings"]) for r in d}
size = {r["team"]: int(r["team_postings"]) for r in d}
print(f"{'duty':16}" + "".join(f"{t[:6]:>8}" for t in TEAMS))
print(f"{'postings':16}" + "".join(f"{size[t]:8}" for t in TEAMS))
for v in verbs:
    print(f"{v:16}" + "".join(f"{share[t, v]:8.0%}" for t in TEAMS))
