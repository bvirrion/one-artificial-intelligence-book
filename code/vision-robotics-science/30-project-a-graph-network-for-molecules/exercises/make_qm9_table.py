"""The derived table of chapter 30, made once from the QM9 archive fetched into .data-cache/qm9
(figshare article 1057646, CC0; see data/vision-robotics-science/LICENSES.md). It reads the
archive as a stream, without unpacking it, and keeps 20,000 molecules drawn at random with seed
30: for each, its GDB SMILES, its HOMO-LUMO gap in eV, its heavy atoms with their hydrogens and
positions, and its bonds with their orders. Only the table is kept.

    python -I make_qm9_table.py <archive> <table>
"""
import csv
import sys
import tarfile

import numpy as np

HARTREE_EV = 27.211386
VALENCE = {"C": 4, "N": 3, "O": 2, "F": 1}
KEEP, TOTAL = 20_000, 133_885


def parse_smiles(s):
    """Atoms and bonds of a SMILES string with only C, N, O, F, the bonds -, = and #, ring
    digits and branches, as the GDB strings are; None for anything else."""
    atoms, bonds, stack, prev, order, rings = [], {}, [], None, 1, {}
    for ch in s:
        if ch in VALENCE:
            atoms.append(ch)
            if prev is not None:
                bonds[(prev, len(atoms) - 1)] = order
            prev, order = len(atoms) - 1, 1
        elif ch in "-=#":
            order = {"-": 1, "=": 2, "#": 3}[ch]
        elif ch == "(":
            stack.append(prev)
        elif ch == ")":
            prev = stack.pop()
        elif ch.isdigit():
            if ch in rings:
                a, o = rings.pop(ch)
                bonds[(min(a, prev), max(a, prev))] = max(o, order)
            else:
                rings[ch] = (prev, order)
            order = 1
        else:
            return None
    if rings or stack:
        return None
    return atoms, sorted((a, b, o) for (a, b), o in bonds.items())


def number(text):
    return float(text.replace("*^", "e"))


def molecule(text):
    lines = text.splitlines()
    n = int(lines[0])
    props = lines[1].split()
    rows = [line.split() for line in lines[2:2 + n]]
    smiles = lines[3 + n].split()[0]
    parsed = parse_smiles(smiles)
    if parsed is None:
        return None
    atoms, bonds = parsed
    heavy = [(r[0], [number(x) for x in r[1:4]]) for r in rows if r[0] != "H"]
    if [e for e, _ in heavy] != atoms:                      # SMILES order must be the file's
        return None
    pos = np.array([p for _, p in heavy])
    hyd = np.array([p for e, p in [(r[0], [number(x) for x in r[1:4]]) for r in rows]
                    if e == "H"]).reshape(-1, 3)
    h = np.zeros(len(atoms), int)
    if len(hyd):
        near = np.linalg.norm(hyd[:, None] - pos[None], axis=2).argmin(1)
        h = np.bincount(near, minlength=len(atoms))
    used = np.zeros(len(atoms), int)
    for a, b, o in bonds:
        used[a] += o
        used[b] += o
        if not 0.9 < np.linalg.norm(pos[a] - pos[b]) < 1.8:  # a bond must look like one
            return None
    if any(used[i] + h[i] != VALENCE[e] for i, e in enumerate(atoms)):
        return None                                         # charged or misread: left out
    return {"id": int(props[1]), "smiles": smiles, "gap": number(props[9]) * HARTREE_EV,
            "atoms": "".join(atoms), "h": "".join(str(int(x)) for x in h),
            "bonds": " ".join(f"{a}-{b}-{o}" for a, b, o in bonds),
            "xyz": " ".join(f"{x:.3f}" for x in pos.ravel())}


def main(archive, table):
    order = np.random.default_rng(30).permutation(np.arange(1, TOTAL + 1))
    rank = {int(i): k for k, i in enumerate(order[:2 * KEEP])}
    found, seen, rejected = {}, 0, 0
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            index = int(member.name.split("_")[1].split(".")[0])
            if index not in rank:
                continue
            seen += 1
            mol = molecule(tar.extractfile(member).read().decode("ascii"))
            if mol is None:
                rejected += 1
            else:
                found[rank[index]] = mol
    kept = [found[k] for k in sorted(found)][:KEEP]
    with open(table, "w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(kept[0]))
        out.writeheader()
        out.writerows(kept)
    print(f"read {seen:,} drawn molecules, left out {rejected:,}, kept {len(kept):,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
