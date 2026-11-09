import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

# The 2000 training pairs of ch. 6, seed 1: two replies to a sum, and the gold rater's choice
# as the truth. Five rater programs label every pair, each giving the true label with its
# stated probability.
pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
labels = R.RaterPanel(R.PANEL, seed=1).label(pairs)
print("rater  stated  measured")
for i, acc in enumerate(R.PANEL):
    print(f"{i:5d}  {acc:6.2f}  {(labels[i] == true).mean():8.3f}")

print("\nagreement" + "".join(f"{j:7d}" for j in range(5)))
for i in range(5):
    print(f"rater {i}  "
          + "".join(f"{R.agreement(labels[i], labels[j]):7.2f}" for j in range(5)))
pairwise = [R.agreement(labels[i], labels[j]) for i in range(5) for j in range(i + 1, 5)]
print(f"mean of the 10 pairs: {np.mean(pairwise):.3f}")
print(f"raters 0 and 1, expected: 0.90 x 0.85 + 0.10 x 0.15 = {0.9 * 0.85 + 0.1 * 0.15:.3f}")
