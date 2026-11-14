"""The cards this chapter reads: for each of six developers, the first card it published
from April to August 2025 for a general-purpose model, typed item by item from the card."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ITEMS = ["content", "jailbreak", "bio", "chem", "radnuc", "cyber", "autonomy", "deception",
         "external", "framework"]
STATES = {"R": "results", "D": "described only", "N": "says not run", "A": "absent"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


cards = load("cards.csv")
cells = load("card_coverage.csv")
for c in cards:
    n = Counter(x["state"] for x in cells if x["card"] == c["card"])
    print(f"{c['card']:12} {c['developer']:16} {c['date']:10}  {c['document']:26}",
          " ".join(f"{s}{n[s]:2}" for s in STATES))
assert len(cells) == len(cards) * len(ITEMS)
print(f"\n{len(cards)} cards x {len(ITEMS)} items = {len(cells)} cells;",
      ", ".join(f"{k} = {v}" for k, v in STATES.items()))
