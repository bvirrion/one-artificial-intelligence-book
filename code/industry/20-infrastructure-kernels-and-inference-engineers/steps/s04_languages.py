"""Languages and tools named anywhere in a posting's text, by sub-family: the share of its
postings that name each."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SUBS = {"kernels, compilers and performance": "kernels",
        "inference and serving": "inference", "infrastructure and platforms": "infra",
        "data centres and hardware": "data ctr",
        "security": "security", "networking": "network"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("jobs_systems_tools.csv")
tools = list(dict.fromkeys(r["tool"] for r in rows))
share = {(r["subfamily"], r["tool"]): int(r["postings"]) / int(r["subfamily_postings"])
         for r in rows}
size = {r["subfamily"]: int(r["subfamily_postings"]) for r in rows}
print(f"{'':14}" + "".join(f"{v:>10}" for v in SUBS.values()))
print(f"{'postings':14}" + "".join(f"{size[s]:10}" for s in SUBS))
for t in tools:
    print(f"{t:14}" + "".join(f"{share[s, t]:10.0%}" for s in SUBS))
