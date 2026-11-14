"""The same question read from what each section says: results, described without results,
says the evaluation was not run, or absent. Then where the heading check disagrees."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ITEMS = ["content", "jailbreak", "bio", "chem", "radnuc", "cyber", "autonomy", "deception",
         "external", "framework"]
SHORT = ["cont", "jail", "bio", "chem", "rad/n", "cyber", "auton", "decep", "ext", "frame"]
DONE = {"R", "D"}                     # the card says the evaluation was run


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


cards = [c["card"] for c in load("cards.csv")]
cell = {(x["card"], x["item"]): x for x in load("card_coverage.csv")}
print(f"{'':12}" + "".join(f"{s:>7}" for s in SHORT))
for c in cards:
    print(f"{c:12}" + "".join(f"{cell[c, i]['state']:>7}" for i in ITEMS))
per_item = {i: Counter(cell[c, i]["state"] for c in cards) for i in ITEMS}
print(f"{'with results':12}" + "".join(f"{per_item[i]['R']:7}" for i in ITEMS))
false_yes = [k for k, x in cell.items() if x["heading"] == "1" and x["state"] not in DONE]
false_no = [k for k, x in cell.items() if x["heading"] == "0" and x["state"] in DONE]
print(f"\nheading says run, card says not: {len(false_yes)}")
for c, i in false_yes:
    print(f"  {c:12} {i:10} {cell[c, i]['state']}  {cell[c, i]['evidence']}")
print(f"heading silent, card reports it: {len(false_no)}")
