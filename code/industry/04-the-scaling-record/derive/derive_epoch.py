"""Derive data/industry/epoch_models.csv from Epoch AI's notable-models table (CC BY 4.0), cached by
tools/fetch_data.py: the columns chapter 4 uses, for the models with a training compute estimate and
a publication date from 2010 on. Run once by hand; the raw file is not committed and CI has no copy."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / ".data-cache/industry/epoch_notable_ai_models_2026-11-13.csv"
OUT = ROOT / "data/industry/epoch_models.csv"
COLUMNS = {"Model": "model", "Organization": "organization", "Publication date": "date", "Domain": "domain",
           "Parameters": "parameters", "Training compute (FLOP)": "compute", "Training dataset size (total)": "dataset",
           "Confidence": "confidence", "Frontier model": "frontier", "Training compute cost (2023 USD)": "cost_2023"}


def derive(raw=RAW):
    rows = list(csv.DictReader(raw.open(encoding="utf8")))
    keep = [r for r in rows if r["Training compute (FLOP)"] and r["Publication date"] >= "2010-01-01"]
    out = []
    for r in sorted(keep, key=lambda r: (r["Publication date"], r["Model"])):
        d = {new: r[old].replace(",", ";").replace("\n", " ").strip() for old, new in COLUMNS.items()}
        d["frontier"] = "yes" if d["frontier"] == "True" else "no"
        d["ledger"] = "F1"
        out.append(d)
    return rows, out


if __name__ == "__main__":
    rows, out = derive()
    with OUT.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*COLUMNS.values(), "ledger"], lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{len(rows)} rows in Epoch's table; {len(out)} kept (compute stated or estimated, from 2010)")
