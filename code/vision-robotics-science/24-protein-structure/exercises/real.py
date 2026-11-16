"""Exercise 8: real chains beside generated ones. Eight small proteins from the PDB (CC0; their
C-alpha positions in data/vision-robotics-science/pdb_ca.csv) against the 50 test chains:
size, contacts per residue at least 6 apart, and how often residue i+4 is within 6.5 A of
residue i, the signature of a helix."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import protein  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]


def describe(pos):
    x = pos - pos.mean(0)
    contact = protein.contacts(pos)
    i, j = np.triu_indices(len(pos), protein.SEP)
    step4 = np.linalg.norm(pos[4:] - pos[:-4], axis=1)
    return (np.sqrt((x ** 2).sum(1).mean()), contact[i, j].sum() / len(pos),
            (step4 < 6.5).mean())


chains = defaultdict(list)
with open(ROOT / "data/vision-robotics-science/pdb_ca.csv", encoding="utf8") as f:
    for row in csv.DictReader(f):
        chains[row["entry"]].append([float(row[k]) for k in "xyz"])
for entry, pos in chains.items():
    rg, per, helix = describe(np.array(pos))
    print(f"{entry}: {len(pos):2d} residues, radius {rg:4.1f} A, contacts per residue {per:.2f}, "
          f"i to i+4 within 6.5 A {helix:.0%}")
gen = np.array([describe(protein.Family(s).pos) for s in range(2000, 2050)])
print(f"generated, 64 residues: radius {gen[:, 0].mean():.1f} A, contacts per residue "
      f"{gen[:, 1].mean():.2f}, i to i+4 within 6.5 A {gen[:, 2].mean():.0%}")
