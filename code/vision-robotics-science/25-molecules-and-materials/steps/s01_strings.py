"""A molecule as a graph and as a string: the walk written from atom 0 as the molecule is
numbered, read back, and the canonical string that every numbering shares."""
import mols
import numpy as np
from lab import molgraphs

g = molgraphs.make_molecule(6)
print("atoms:", " ".join(f"{k}{a}" for k, a in enumerate(g.atoms)))
print("bonds:", " ".join(f"{a}-{b}" + ("=" if o == 2 else "") for a, b, o in g.bonds))
s = mols.write(g)
print("written from atom 0:", s)
back = mols.parse(s)
print(f"read back: {back.n} atoms, {len(back.bonds)} bonds, hydrogens "
      f"{molgraphs.hydrogens(back).sum()} (the original {molgraphs.hydrogens(g).sum()})")
rng = np.random.default_rng(0)
for _ in range(3):
    other = molgraphs.permute(g, rng.permutation(g.n))
    print(f"renumbered: written {mols.write(other):24s} canonical {mols.canonical(other)}")
