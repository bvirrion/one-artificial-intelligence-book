"""A family: couplings between the letters of every pair of residues in contact, drawn at
random, and 1,000 sequences drawn from the Potts model they define, by Gibbs sampling. Here
the sequences are independent draws, an ideal; s04 makes them related."""
import numpy as np
import protein

fam = protein.Family(2000)
pairs = int(np.triu(fam.contact).sum())
print(f"couplings on {pairs} pairs in contact, {protein.Q} x {protein.Q} numbers each")
msa = fam.sample(1000, 0, tree=False)
for s in msa[:5]:
    print("".join(protein.AMINO[a] for a in s[:56]))
same = (msa[:200, None] == msa[None, :200]).mean(-1)[np.triu_indices(200, 1)]
print(f"two sequences share {same.mean():.0%} of their letters on average")
