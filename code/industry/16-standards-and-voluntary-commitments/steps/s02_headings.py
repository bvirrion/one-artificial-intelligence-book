"""Which cards report each evaluation, by the quick method: an item counts as covered when a
heading of the card names it."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ITEMS = ["content", "jailbreak", "bio", "chem", "radnuc", "cyber", "autonomy", "deception",
         "external", "framework"]
SHORT = ["cont", "jail", "bio", "chem", "rad/n", "cyber", "auton", "decep", "ext", "frame"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


cards = [c["card"] for c in load("cards.csv")]
heading = {(x["card"], x["item"]): x["heading"] == "1" for x in load("card_coverage.csv")}
print(f"{'':12}" + "".join(f"{s:>7}" for s in SHORT))
for c in cards:
    print(f"{c:12}" + "".join(f"{'yes' if heading[c, i] else '-':>7}" for i in ITEMS))
covered = sum(heading.values())
print(f"\ncovered by heading: {covered} of {len(heading)} cells")
print("chemistry evaluated by:", ", ".join(c for c in cards if heading[c, "chem"]))
print("radiological/nuclear evaluated by:",
      ", ".join(c for c in cards if heading[c, "radnuc"]))
