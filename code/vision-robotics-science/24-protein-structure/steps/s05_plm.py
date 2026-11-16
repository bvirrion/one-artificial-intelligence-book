"""Direct couplings: fit the Potts model itself, by pseudolikelihood, and rank pairs by the
size of their fitted couplings. A chain of contacts a-b-c makes a and c covary without
touching; a fitted coupling between a and c need not."""
import numpy as np
import protein

rows = []
for fam in map(protein.Family, range(2000, 2005)):
    msa = fam.sample(1000, 0)
    mi = protein.apc(protein.mutual_information(msa))
    plm = protein.apc(protein.pseudolikelihood(msa))
    rows.append([protein.precision(mi, fam.contact), protein.precision(plm, fam.contact),
                 protein.precision(mi, fam.contact, top=64),
                 protein.precision(plm, fam.contact, top=64)])
    print(f"family {fam.seed}: MI with APC {rows[-1][0]:.2f}, "
          f"pseudolikelihood {rows[-1][1]:.2f}")
mean = np.mean(rows, 0)
print(f"mean of 5 at L/5: MI with APC {mean[0]:.2f}, pseudolikelihood {mean[1]:.2f}")
print(f"mean of 5 at L  : MI with APC {mean[2]:.2f}, pseudolikelihood {mean[3]:.2f}")
