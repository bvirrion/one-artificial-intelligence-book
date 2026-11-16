"""The derived table of exercise 8: the C-alpha positions of eight small proteins, first model
and first chain, from the PDB entries fetched once into .data-cache/pdb (CC0; see
data/vision-robotics-science/LICENSES.md). Only the table is kept; it is what real.py reads."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ENTRIES = ("1UBQ", "1PGA", "1CRN", "1ENH", "2CI2", "1SHG", "1BDD", "1VII")


def c_alphas(path):
    fields, rows = [], []
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("_atom_site."):
            fields.append(line.split(".", 1)[1].strip())
        elif fields and line.startswith(("ATOM", "HETATM")):
            rows.append(dict(zip(fields, line.split(), strict=False)))
    rows = [r for r in rows if r["group_PDB"] == "ATOM" and r["label_atom_id"] == "CA"
            and r.get("pdbx_PDB_model_num", "1") == "1" and r["label_alt_id"] in (".", "A")]
    chain = rows[0]["auth_asym_id"]
    return [(int(r["auth_seq_id"]), r["label_comp_id"], float(r["Cartn_x"]),
             float(r["Cartn_y"]), float(r["Cartn_z"])) for r in rows if r["auth_asym_id"] == chain]


with open(ROOT / "data/vision-robotics-science/pdb_ca.csv", "w", newline="",
          encoding="utf8") as f:
    out = csv.writer(f)
    out.writerow(["entry", "residue", "name", "x", "y", "z"])
    for entry in ENTRIES:
        for row in c_alphas(ROOT / ".data-cache/pdb" / f"{entry}.cif"):
            out.writerow([entry, *row[:2], *(f"{v:.3f}" for v in row[2:])])
