"""Molecule-like graphs from lab/molgraphs.py: one molecule's atoms, bonds and adjacency
matrix, and what a dataset of 2,000 of them holds."""
import numpy as np
from lab import molgraphs

g = molgraphs.make_molecule(118)
h = molgraphs.hydrogens(g)
pairs = enumerate(zip(g.atoms, h, strict=True))
print("atoms:    ", "  ".join(f"{k}:{a}H{n}" for k, (a, n) in pairs))
print("bonds:    ", "  ".join(f"{i}-{j}" + ("=" if o == 2 else "") for i, j, o in g.bonds))
print("adjacency:")
for k, row in enumerate(molgraphs.adjacency(g).astype(int)):
    print(f"  {k}  " + " ".join(map(str, row)) + f"   degree {row.sum()}")
graphs, gaps = molgraphs.make_dataset(2000, 0)
sizes = np.array([x.n for x in graphs])
rings = np.bincount([molgraphs.ring_count(x) for x in graphs])
print(f"2,000 molecules: {sizes.min()} to {sizes.max()} heavy atoms, mean "
      f"{sizes.mean():.1f}; no ring {rings[0]}, one {rings[1]}, two {rings[2]}")
print(f"Hueckel gap: mean {gaps.mean():.3f}, from {gaps.min():.3f} to {gaps.max():.3f}")
