"""The data: 20,000 QM9 molecules and their HOMO-LUMO gaps, and the two splits, made once
and never changed: random, and by scaffold."""
from collections import Counter

import numpy as np
import qm9

mols = qm9.load()
gap = np.array([m.gap for m in mols])
size = Counter(m.n for m in mols)
print(f"{len(mols):,} molecules; gap {gap.mean():.2f} eV on average, spread {gap.std():.2f}, "
      f"{gap.min():.2f} to {gap.max():.2f}")
print("heavy atoms: " + ", ".join(f"{k}: {size[k]:,}" for k in sorted(size)))
print(f"with fluorine {sum('F' in m.atoms for m in mols)}; with a triple bond "
      f"{sum((m.bonds[:, 2] == 3).any() for m in mols):,}; without a ring "
      f"{sum(qm9.rings(m) == 0 for m in mols):,}")
names = [qm9.scaffold(m) for m in mols]
largest = Counter(names).most_common(1)[0][1]
print(f"{len(set(names)):,} scaffolds; the largest group (no ring) holds {largest:,}")


def size_of(rows):
    return np.mean([mols[i].n for i in rows])


for how in ("random", "scaffold"):
    train, valid, test = qm9.split(how)
    seen = {names[i] for i in train}
    new = np.mean([names[i] not in seen for i in test])
    print(f"{how:8s}: {len(train):,} / {len(valid):,} / {len(test):,}; test scaffolds unseen "
          f"{new:4.0%}; mean gap {gap[test].mean():.2f}, size {size_of(test):.2f}")
