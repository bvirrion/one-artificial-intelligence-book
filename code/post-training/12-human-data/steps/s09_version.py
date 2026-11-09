import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

# Item 1000 on, the guideline is version 2, which says "prefer the clearer answer"; the same
# five raters read it as "prefer the shorter". Every label is stored with the version its rater
# saw.
pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
labels = R.RaterPanel(R.PANEL, seed=1).label(pairs, version_at=1000)
version = np.where(np.arange(len(pairs)) < 1000, 1, 2)
differ = np.array([len(a) != len(b) for _, a, b, _ in pairs])
shorter_is_a = np.array([len(a) < len(b) for _, a, b, _ in pairs])

# What a team sees without the truth, by version: agreement, and the share of labels that pick
# the shorter reply (on pairs of unequal length), with a two-proportion z-score between the
# versions.
print("version  agreement  picks the shorter   (majority right: the truth, unseen)")
shares = []
for v in (1, 2):
    lab, d = labels[:, version == v], differ[version == v]
    agree = np.mean([R.agreement(lab[i], lab[j]) for i in range(5) for j in range(i + 1, 5)])
    picks = (lab[:, d] == shorter_is_a[version == v][d]).mean()
    shares.append((picks, lab[:, d].size))
    print(f"{v:7d}  {agree:9.3f}  {picks:17.3f}   "
          f"({(R.majority(lab) == true[version == v]).mean():.3f})")
(p1, n1), (p2, n2) = shares
pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
print(f"z = {(p2 - p1) / np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2)):.1f} on {n1} and "
      f"{n2} labels")
