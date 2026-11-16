"""Exercise 5: indirect couplings. Of the top L pairs at least 6 apart that are not in
contact, how many are two contacts apart, a-b-c with a and c both touching b? For MI with
APC and for the pseudolikelihood couplings, on the five families of s05."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import protein  # noqa: E402

totals = {"MI with APC": [0, 0, 0], "pseudolikelihood": [0, 0, 0]}
for fam in map(protein.Family, range(2000, 2005)):
    msa = fam.sample(1000, 0)
    c = fam.contact.astype(int)
    two = (c @ c > 0) & ~fam.contact
    i, j = np.triu_indices(64, protein.SEP)
    for name, score in (("MI with APC", protein.apc(protein.mutual_information(msa))),
                        ("pseudolikelihood", protein.apc(protein.pseudolikelihood(msa)))):
        best = np.argsort(-score[i, j], kind="stable")[:64]
        a, b = i[best], j[best]
        wrong = ~fam.contact[a, b]
        totals[name][0] += 64
        totals[name][1] += int(wrong.sum())
        totals[name][2] += int((wrong & two[a, b]).sum())
for name, (n, wrong, indirect) in totals.items():
    print(f"{name:16s}: {wrong} of {n} top pairs not in contact, {indirect} of them two "
          f"contacts apart")
