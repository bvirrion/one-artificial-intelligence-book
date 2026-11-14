"""What the job boards show: how many postings state a base-salary range (chapter 21's
count), and how many say anything of equity, by firm and by how they say it. None states
an amount."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


ranges, total = defaultdict(int), defaultdict(int)
for r in load("jobs_pay_structure.csv"):
    total[r["firm"]] += int(r["postings"])
    ranges[r["firm"]] += int(r["postings"]) * (r["ranges_stated"] != "0")
equity, amount = defaultdict(dict), defaultdict(int)
for r in load("jobs_equity.csv"):
    equity[r["firm"]][r["how"]] = int(r["postings"])
    amount[r["firm"]] += int(r["amount_stated"])
print(f"{'firm':10} {'postings':>8} {'salary range':>13} {'equity: flag':>13} "
      f"{'sentence':>9} {'amount':>7}")
for firm in total:
    e = equity[firm]
    print(f"{firm:10} {total[firm]:8} {ranges[firm]:13} {e['a flag in the posted pay']:13} "
          f"{e['a sentence in the text']:9} {amount[firm]:7}")
said = sum(e["a flag in the posted pay"] + e["a sentence in the text"]
           for e in equity.values())
print(f"equity mentioned in {said} of {sum(total.values())} postings; "
      f"an amount in {sum(amount.values())}")
