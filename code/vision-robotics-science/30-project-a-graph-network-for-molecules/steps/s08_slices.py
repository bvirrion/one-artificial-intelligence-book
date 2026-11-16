"""Error by slice on the scaffold test set: rings, size, triple bonds (no test molecule
has fluorine). The networks' errors are the mean of their five seeds' errors; where does
each model win?"""
import numpy as np
import qm9
import runs

mols = qm9.load()
test = qm9.split("scaffold")[2]
trees = runs.errors(runs.baseline("scaffold"), "scaffold")
net = np.mean([runs.errors(runs.network("scaffold", s), "scaffold") for s in range(5)], 0)
geo = np.mean([runs.errors(runs.network("scaffold", s, geo=True), "scaffold")
               for s in range(5)], 0)
slices = {"rings": [qm9.rings(mols[i]) for i in test],
          "nine heavy atoms": [mols[i].n == 9 for i in test],
          "a triple bond": [bool((mols[i].bonds[:, 2] == 3).any()) for i in test]}
print(f"{'slice':22s} {'count':>6s} {'trees':>7s} {'graph':>7s} {'+ 3D':>7s}")
for name, values in slices.items():
    values = np.array(values)
    for v in sorted(set(values.tolist())):
        k = values == v
        print(f"{name + ' ' + str(v):22s} {k.sum():6d} {trees[k].mean():7.3f} "
              f"{net[k].mean():7.3f} {geo[k].mean():7.3f}")
