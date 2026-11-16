"""Real families are related: their sequences descend from common ancestors and share
mutations that no contact explains. The same 20 families, sampled down a tree, with and
without the average product correction."""
import numpy as np
import protein

rows = []
for fam in map(protein.Family, range(2000, 2020)):
    row = []
    for tree in (False, True):
        msa = fam.sample(1000, 0, tree=tree)
        mi = protein.mutual_information(msa)
        row += [protein.precision(mi, fam.contact), protein.precision(protein.apc(mi),
                                                                       fam.contact)]
    row.append(protein.weights(msa).sum())
    rows.append(row)
mean = np.mean(rows, 0)
print(f"independent draws: MI {mean[0]:.2f}, MI with APC {mean[1]:.2f}")
print(f"down a tree      : MI {mean[2]:.2f}, MI with APC {mean[3]:.2f}; "
      f"effective sequences {mean[4]:.0f} of 1,000")
