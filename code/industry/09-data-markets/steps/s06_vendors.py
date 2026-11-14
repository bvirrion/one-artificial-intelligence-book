"""What five human-data vendors say about themselves on their own pages, read the same day,
and the few figures they state."""
import csv
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


for v in load("vendors.csv"):
    print(f"{v['vendor']:9} listed: {v['listed']:9} sells: {v['says_it_sells']}")
    print(textwrap.fill(f"states: {v['states']}", 90, initial_indent="    ",
                        subsequent_indent="            "))
fig = {(r["vendor"], r["item"]): float(r["value"]) for r in load("vendor_figures.csv")}
google = fig["Appen", "revenue from Google FY2023"] / fig["Appen", "revenue FY2023"]
print(f"Appen's revenue from one customer, FY2023: {google:.1%}")
both = (fig["Scale AI", "leading generative AI model builders powered by Scale"]
        + fig["Labelbox", "leading US AI labs that post-train and evaluate on Labelbox"])
print(f"two vendors' claims on 'leading' labs add up to {both:.0f}%;\n"
      f"    if both meant the same labs, at least {both - 100:.0f}% would use both")
