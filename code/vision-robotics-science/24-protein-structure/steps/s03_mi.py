"""Coevolution: residues in contact must keep compatible letters, so their columns vary
together. Mutual information between columns, ranked, against the true contacts; precision
at L/5, the share of the 12 top pairs at least 6 apart that touch."""
import numpy as np
import protein

fam = protein.Family(2000)
msa = fam.sample(1000, 0, tree=False)
mi = protein.mutual_information(msa)
i, j = np.triu_indices(64, protein.SEP)
for k in np.argsort(-mi[i, j])[:5]:
    a, b = i[k], j[k]
    d = np.linalg.norm(fam.pos[a] - fam.pos[b])
    print(f"residues {a:2d} and {b:2d}: MI {mi[a, b]:.3f}, {d:4.1f} A apart")
print(f"family 2000: precision at L/5 {protein.precision(mi, fam.contact):.2f}")
scores = [protein.precision(protein.mutual_information(f.sample(1000, 0, tree=False)),
                            f.contact) for f in map(protein.Family, range(2000, 2020))]
print(f"20 families: mean precision at L/5 {np.mean(scores):.2f}")
