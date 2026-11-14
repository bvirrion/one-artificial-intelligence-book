"""What the open-weight models of Epoch AI's table release since 2023: the terms of the
weights against those of the training code, and the same for the largest of them."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/epoch_open.csv").open(encoding="utf8")))
open_weights = [r for r in rows
                if r["accessibility"].startswith("Open weights") and r["date"] >= "2023"]


def short(label):
    return (label or "no label").removeprefix("Open weights (").rstrip(")")


CODE = {"Open source": "open source", "Open (non-commercial)": "non-commercial",
        "Open (restricted use)": "restricted", "Unreleased": "unreleased", "": "no label"}
pairs = Counter((short(r["accessibility"]), r["training_code"]) for r in open_weights)
print(f"{len(open_weights)} open-weight models since 2023; columns: training code")
print(f"{'weights':16}" + "".join(f"{head:>15}" for head in CODE.values()))
for weights in ("unrestricted", "restricted use", "non-commercial"):
    print(f"{weights:16}" + "".join(f"{pairs[weights, c]:>15}" for c in CODE))

sized = [r for r in open_weights if r["compute"]]
largest = sorted(sized, key=lambda r: -float(r["compute"]))
print("\nthe ten largest by training compute:")
for r in largest[:10]:
    code = r["training_code"] or "no label"
    print(f"  {r['model'][:31]:32}{r['date']}  {float(r['compute']):.1e}  code: {code}")
