"""Chapter 30's molecules: the derived QM9 table (20,000 molecules, CC0, cached only), each as
a graph with its heavy atoms' positions and its HOMO-LUMO gap in eV; their features, rings,
scaffolds and fingerprints; the splits.

    load() -> list of Mol; Mol.atoms, .h, .bonds (rows a, b, order), .pos, .gap, .smiles
    rings(m) -> independent rings; scaffold(m) -> a key shared by molecules with the same
        ring systems and linkers ("" for none)
    fingerprint(m) -> 2048 hashed counts of circular environments, plus 12 counts
    split(mols, how) -> (train, valid, test) index arrays, 80/10/10: "random" or "scaffold"
"""
import csv
import zlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
TABLE = ROOT / ".data-cache" / "qm9" / "qm9_derived.csv"  # approved 2026-11-14, cached only
ELEMENTS = ("C", "N", "O", "F")


@dataclass
class Mol:
    atoms: tuple
    h: np.ndarray
    bonds: np.ndarray
    pos: np.ndarray
    gap: float
    smiles: str

    @property
    def n(self):
        return len(self.atoms)


@cache
def load():
    out = []
    with open(TABLE, encoding="utf8") as f:
        for r in csv.DictReader(f):
            bonds = [tuple(int(x) for x in b.split("-")) for b in r["bonds"].split()]
            out.append(Mol(tuple(r["atoms"]), np.array([int(c) for c in r["h"]]),
                           np.array(bonds, int).reshape(-1, 3),
                           np.array(r["xyz"].split(), float).reshape(-1, 3),
                           float(r["gap"]), r["smiles"]))
    return out


def rings(m):
    """Bonds minus atoms plus one: the number of independent rings of a connected graph."""
    return len(m.bonds) - m.n + 1


def _colours(atoms, bonds, n, start):
    """Weisfeiler-Lehman refinement from `start`, with bond orders: a hash of the graph."""
    near = [[] for _ in range(n)]
    for a, b, o in bonds:
        near[a].append((o, b))
        near[b].append((o, a))
    colour = list(start)
    for _ in range(n):
        colour = [zlib.crc32(repr((colour[i], sorted((o, colour[j]) for o, j in near[i])))
                             .encode()) for i in range(n)]
    return colour


def scaffold(m):
    """Bemis-Murcko style: strip atoms with one bond until none is left; what remains is the
    ring systems and the chains joining them, keyed by a hash of its graph."""
    keep = np.ones(m.n, bool)
    while True:
        deg = np.zeros(m.n, int)
        for a, b, _ in m.bonds:
            if keep[a] and keep[b]:
                deg[a] += 1
                deg[b] += 1
        ends = keep & (deg <= 1)
        if not ends.any():
            break
        keep &= ~ends
    if not keep.any():
        return ""
    index = np.cumsum(keep) - 1
    bonds = [(index[a], index[b], o) for a, b, o in m.bonds if keep[a] and keep[b]]
    atoms = [e for e, k in zip(m.atoms, keep, strict=True) if k]
    colour = _colours(atoms, bonds, len(atoms), atoms)
    return f"{len(atoms)}-{len(bonds)}-{sorted(colour)}"


def fingerprint(m, radius=2, bits=2048):
    """Counts of circular environments in the manner of ECFP (each atom's element, degree,
    hydrogens and ring membership, grown by its neighbours and bond orders), hashed into
    `bits`, then 12 plain counts: atoms of each element, hydrogens, bonds of each order,
    rings, and atoms in rings."""
    deg = np.bincount(m.bonds[:, :2].ravel(), minlength=m.n)
    ring = in_ring(m)
    ident = [zlib.crc32(repr((m.atoms[i], int(deg[i]), int(m.h[i]), bool(ring[i]))).encode())
             for i in range(m.n)]
    near = [[] for _ in range(m.n)]
    for a, b, o in m.bonds:
        near[a].append((o, b))
        near[b].append((o, a))
    out = np.zeros(bits + 12, np.float32)
    for _ in range(radius + 1):
        for x in ident:
            out[x % bits] += 1
        ident = [zlib.crc32(repr((ident[i], sorted((o, ident[j]) for o, j in near[i])))
                            .encode()) for i in range(m.n)]
    counts = [m.atoms.count(e) for e in ELEMENTS] + [int(m.h.sum())]
    counts += [int((m.bonds[:, 2] == o).sum()) for o in (1, 2, 3)]
    out[bits:] = counts + [rings(m), int(ring.sum()), m.n, 0]
    return out


def in_ring(m):
    """An atom is in a ring if removing one of its bonds leaves its ends connected."""
    out = np.zeros(m.n, bool)
    for k, (a, b, _) in enumerate(m.bonds):
        rest = np.delete(m.bonds, k, 0)
        seen, todo = {a}, [a]
        while todo:
            u = todo.pop()
            for x, y, _ in rest:
                for p, q in ((x, y), (y, x)):
                    if p == u and q not in seen:
                        seen.add(q)
                        todo.append(q)
        if b in seen:
            out[a] = out[b] = True
    return out


@cache
def split(how):
    """80/10/10. "random": molecules shuffled with seed 30. "scaffold": whole scaffold groups,
    the largest first, fill training, then validation; the test set gets the rarest."""
    mols = load()
    n = len(mols)
    if how == "random":
        order = np.random.default_rng(30).permutation(n)
    else:
        groups = {}
        for i, m in enumerate(mols):
            groups.setdefault(scaffold(m), []).append(i)
        ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
        order = np.array([i for g in ordered for i in g])
    a, b = int(0.8 * n), int(0.9 * n)
    return np.sort(order[:a]), np.sort(order[a:b]), np.sort(order[b:])
