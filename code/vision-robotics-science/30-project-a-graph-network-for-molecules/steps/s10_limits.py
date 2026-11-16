"""What the model cannot do. Both models trained again without molecules of nine heavy atoms
and without fluorine, then tested on scaffold-split molecules like their training data, on
nine-atom ones, and on all 300 molecules with fluorine, none of which they saw."""
import numpy as np
import qm9
import runs

mols = qm9.load()
test = qm9.split("scaffold")[2]
train, _ = runs.chosen("scaffold", "small")
nine = np.array([mols[i].n == 9 for i in test])
fluor = np.array([i for i, m in enumerate(mols) if "F" in m.atoms])
print(f"training molecules: {len(train):,} of 16,000 (at most 8 heavy atoms, no fluorine)")
print(f"tested: {(~nine).sum()} like them, {nine.sum():,} with nine atoms, {len(fluor)} with "
      "fluorine")
gaps = runs.gaps()
for name, full, part in (("trees", runs.baseline("scaffold"),
                          runs.baseline("scaffold", only="small")),
                         ("graph", runs.network("scaffold", 0),
                          runs.network("scaffold", 0, only="small"))):
    a, b = runs.errors(full, "scaffold"), runs.errors(part, "scaffold")
    f = np.abs(np.array(part["pred"])[fluor] - gaps[fluor])
    print(f"{name}: like training {b[~nine].mean():.3f} (all data {a[~nine].mean():.3f}), "
          f"nine atoms {b[nine].mean():.3f} ({a[nine].mean():.3f}), fluorine {f.mean():.3f}")
