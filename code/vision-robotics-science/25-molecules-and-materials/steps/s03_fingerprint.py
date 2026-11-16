"""A hashed circular fingerprint, and gradient-boosted trees on it: the baseline, on a
random split of the 10,000 molecules, 8,000 to train and 2,000 to test."""
import mols
import numpy as np
import runs
from lab import molgraphs

g = molgraphs.make_molecule(6)
bits = mols.fingerprint(g)
print(f"molecule {mols.canonical(g)}: {int(bits.sum())} of {len(bits)} bits set:",
      " ".join(str(k) for k in np.flatnonzero(bits)[:8]), "...")
_, gap = runs.data()
train, test = runs.splits()["random"]
error = np.abs(runs.baseline("random") - gap[test]).mean()
mean = np.abs(gap[train].mean() - gap[test]).mean()
print(f"random split, {len(train):,} / {len(test):,}: trees on fingerprints, test error "
      f"{error:.3f}; the mean {mean:.3f}")
