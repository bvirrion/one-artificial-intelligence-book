"""Nine released models and the clauses of the licence each ships with, typed from the
licence texts: a monthly-user limit on commercial use, uses that the licence or its policy
forbids, a rule on the names of derived models, and whether the licensor may restrict use
remotely."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


releases = load("licences.csv")
for r in releases:
    mau = r["commercial_mau_limit"]
    limit = f"{int(mau) / 1e6:.0f}M users" if mau else "--"
    banned = r["banned_uses"].replace(";", ", ") or "--"
    print(f"{r['release']:15} {r['licence']:27} {limit:10} {banned}")
