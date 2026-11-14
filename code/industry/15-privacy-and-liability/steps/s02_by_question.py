"""Actions by the question they answer and by outcome, as each was decided: against
the party, still open, measures taken, or for the party. An action may answer several
questions."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
QUESTIONS = ["lawful_basis", "transparency", "accuracy", "minors", "security", "assessment",
             "liability"]
CLASS = {"limitation": "against", "fine": "against", "undertaking": "against",
         "liable": "against", "inquiry": "open", "proceeds": "open", "paused": "measures",
         "measures": "measures", "lifted": "measures", "not liable": "for",
         "dismissed": "for", "opposition upheld": "for"}
SIDES = ["against", "open", "measures", "for"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("enforcement.csv")
actions = [r for r in rows if not r["changes"]]
print(f"{'question':13} {'n':>2}  " + " ".join(f"{s:>8}" for s in SIDES) + "  parties")
for q in QUESTIONS:
    hit = [r for r in actions if q in r["questions"].split(";")]
    n = {s: sum(CLASS[r["outcome"]] == s for r in hit) for s in SIDES}
    who = sorted({p for r in hit for p in r["party"].split(";")})
    print(f"{q:13} {len(hit):2}  " + " ".join(f"{n[s]:8}" for s in SIDES), f"{len(who):8}")
kinds = {k: sum(r["kind"] == k for r in actions) for k in ("regulator", "court")}
tags = sum(r["questions"].count(";") + 1 for r in actions)
print(f"\n{len(actions)} actions: {kinds['regulator']} by regulators,",
      f"{kinds['court']} by courts; {tags} question tags")
