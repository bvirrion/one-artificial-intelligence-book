"""API list prices per million tokens as each provider announced them, and the blended price
that weights input three to one, as Epoch AI's tracker does."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def blended(r, inputs=3, outputs=1):
    return (inputs * r["input"] + outputs * r["output"]) / (inputs + outputs)


prices = load("api_prices_history.csv")
for r in prices:
    r["input"], r["output"] = float(r["input_usd_m"]), float(r["output_usd_m"])

print("date       provider  model                 input   output   blended  basis")
for r in prices:
    print(f"{r['date']} {r['provider']:9} {r['model']:21} {r['input']:6.3f}"
          f" {r['output']:7.2f}  {blended(r):7.3f}  {r['basis']}")
dear, cheap = max(prices, key=blended), min(prices, key=blended)
print(f"dearest / cheapest blended: {blended(dear) / blended(cheap):.0f}x"
      f" ({dear['model']} / {cheap['model']})")
