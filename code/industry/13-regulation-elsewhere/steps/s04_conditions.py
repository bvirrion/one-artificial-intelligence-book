"""The same comparison with each text's conditions: only models released by the date, only texts
applying on it, the biology clause read as 'primarily', and the conditions no table can check
listed instead of ignored. Each cell reads: models above the number -> left after the checks."""
import csv
import operator
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OPS = {">": operator.gt, ">=": operator.ge}
DATES = [date(2024, 12, 31), date(2026, 11, 13), date(2027, 1, 1)]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


models = load("epoch_models.csv")
texts = {r["instrument"]: r for r in load("instruments.csv")}


def in_effect(t, when):
    text = texts[t["instrument"]]
    start, end = t["applies"] or text["effective"], text["ended"]
    return bool(start) and date.fromisoformat(start) <= when and not (
        end and date.fromisoformat(end) <= when)


def cell(t, when):
    out = [m for m in models if date.fromisoformat(m["date"]) <= when
           and OPS[t["op"]](float(m["compute"]), float(t["flop"]))]
    kept = out if in_effect(t, when) else []
    if "biological" in t["other"]:
        kept = [m for m in kept if m["domain"] == "Biology"]   # tagged Biology and nothing else
    return f"{len(out):3d} -> {len(kept):<3d}"


print(f"{'provision':44}" + "".join(f"{d.isoformat():>12}" for d in DATES))
for t in load("thresholds.csv"):
    name = t["instrument"].split(" (")[0] + ", " + t["provision"]
    print((f"{name:44}" + "".join(f"   {cell(t, d)}" for d in DATES)).rstrip())
print("\nstill open after every check a table allows:")
for t in load("thresholds.csv"):
    opens = [c for c in t["other"].split("; ") if c and "biological" not in c]
    if t["revenue_usd"]:
        opens.append(f"large if revenue > ${float(t['revenue_usd']) / 1e6:.0f}M")
    if "fine-tuning" in t["counts"]:
        near = [m for m in models if float(t["flop"]) / 2 < float(m["compute"]) <= float(t["flop"])]
        opens.append(f"{len(near)} within 2x below (fine-tuning counts)")
    if opens:
        print(f"  {t['instrument'].split(' (')[0]}: " + "; ".join(opens))
