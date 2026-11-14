"""What two sets of voluntary commitments ask cards to show, against what the cards of their
signatories show. A commitment names areas; the card's typed state says what it reports."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SIGNER = {"Google DeepMind": "Google"}     # the developer as the signatory list names it


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


cards = load("cards.csv")
cell = {(x["card"], x["item"]): x["state"] for x in load("card_coverage.csv")}
for m in load("commitments.csv"):
    items, signers = m["items"].split(";"), m["signers"].split(";")
    print(f"{m['id']} {m['text']} ({m['date']}), {len(signers)} signers")
    print("  asks about:", ", ".join(items))
    out = []
    for c in cards:
        if SIGNER.get(c["developer"], c["developer"]) not in signers:
            out.append(c["card"])
            continue
        states = [cell[c["card"], i] for i in items]
        print(f"  {c['card']:12} {' '.join(states):20} with results {states.count('R')}",
              f"of {len(items)}")
    print("  not signed:", ", ".join(out))
