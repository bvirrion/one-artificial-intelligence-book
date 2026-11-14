"""Derive data/industry/epoch_orgs.csv from Epoch AI's notable-models table (CC BY 4.0), cached by
tools/fetch_data.py: for every model published from 2015 on, its organisations, Epoch's categorisation
of them and their countries, the model's accessibility, the frontier flag and the training compute.
Run once by hand; the raw file is not committed and CI has no copy."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / ".data-cache/industry/epoch_notable_ai_models_2026-11-13.csv"
OUT = ROOT / "data/industry/epoch_orgs.csv"
COLUMNS = {"Model": "model", "Organization": "organization", "Publication date": "date",
           "Organization categorization": "categorization", "Country (of organization)": "country",
           "Model accessibility": "accessibility",
           "Frontier model": "frontier", "Training compute (FLOP)": "compute"}


def derive(raw=RAW):
    rows = list(csv.DictReader(raw.open(encoding="utf8")))
    out = []
    for r in sorted(rows, key=lambda r: (r["Publication date"], r["Model"])):
        if r["Publication date"] < "2015-01-01":
            continue
        d = {new: ";".join(v.strip() for v in r[old].replace("\n", " ").split(",")).strip()
             for old, new in COLUMNS.items()}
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
    print(f"{len(rows)} rows in Epoch's table; {len(out)} kept (published from 2015)")
