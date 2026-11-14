"""The volume limits of the 2025 and 2026 rules, counted in the chips they would let
through."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def tpp(r):
    """Total processing performance: dense tera-operations a second times the bit length. The
    rules count dense operations, so a figure quoted with sparsity is halved."""
    dense = float(r["tflops_16bit"]) / (2 if r["with_sparsity"] == "yes" else 1)
    return dense * 16


def yes(caught):
    return "yes" if caught else "no "


chips = {c["chip"]: c for c in load("datacentre_chips.csv")}
H100 = tpp(chips["H100 SXM"])
for cap in load("export_caps.csv"):
    if cap["unit"] == "TPP":
        value = float(cap["value"])
        print(f"{cap['item']}: {value:,.0f} TPP = {value / H100:,.0f} H100s")
    else:
        print(f"{cap['item']}: {cap['value']} {cap['unit']}")
