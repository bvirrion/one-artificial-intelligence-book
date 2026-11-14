"""The power a training cluster draws, from its accelerators' system power and the facility's
PUE, set against a household's use and against the agencies' totals."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


inputs = {r["item"]: float(r["value"]) for r in load("compute_inputs.csv")}  # chapter 7's
power = {(r["scope"], r["year"], r["quantity"]): r for r in load("power.csv")}
PER_GPU_KW = inputs["system_max_power"] / inputs["gpus_per_system"]  # the server, at its peak
HOUSEHOLD_KWH = float(power["US residential customer", "2022", "electricity bought"]["value"])
US_2023 = float(power["US data centres", "2023", "electricity"]["value"])
WORLD_2024 = float(power["world data centres", "2024", "electricity"]["value"])


def site(gpus, pue):
    """Facility power in MW, and energy in TWh for a year at that draw."""
    mw = gpus * PER_GPU_KW * pue / 1e3
    return mw, mw * 8760 / 1e6


for pue in (inputs["pue_best_fleet"], inputs["pue"]):
    mw, twh = site(100_000, pue)
    print(f"100,000 GPUs at PUE {pue}: {mw:.0f} MW; {twh:.2f} TWh a year at full draw; "
          f"{twh * 1e9 / HOUSEHOLD_KWH:,.0f} households")
    print(f"    {twh / US_2023:.2%} of US data centres in 2023, "
          f"{twh / WORLD_2024:.2%} of the world's in 2024")
