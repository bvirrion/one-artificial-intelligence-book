from math import comb

from lab import raters as R
from lab.rm_trials import chapter_pairs

# Five raters of equal accuracy p, independent: the majority's accuracy measured, and from the
# binomial sum.
pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
print("p      one rater   majority of 5   binomial")
for p in (0.55, 0.6, 0.7, 0.8, 0.9):
    labels = R.RaterPanel([p] * 5, seed=2).label(pairs)
    exact = sum(comb(5, k) * p ** k * (1 - p) ** (5 - k) for k in (3, 4, 5))
    print(f"{p:<5}  {(labels[0] == true).mean():9.3f}   "
          f"{(R.majority(labels) == true).mean():13.3f}   {exact:8.3f}")

# The panel of unequal raters: its majority against its best rater.
labels = R.RaterPanel(R.PANEL, seed=1).label(pairs)
print(f"panel {R.PANEL}: best rater {(labels[0] == true).mean():.3f}, "
      f"majority {(R.majority(labels) == true).mean():.3f}")
print(f"items where the best rater is right and the majority wrong: "
      f"{((labels[0] == true) & (R.majority(labels) != true)).mean():.3f}")
