import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

# The guideline says "prefer the clearer answer". Panel A reads it as meant, the right sum;
# panel B, five careful raters, all read "clearer" as "shorter". Mean pairwise agreement, and
# how often each panel's majority is right.
pairs, _ = chapter_pairs(1)
true, short = R.truth(pairs), R.shorter_label(pairs)
print(f"pairs where the shorter reply is the right one: {(short == true).mean():.3f}")
print("panel                    agreement   majority right   raters right")
for name, raters in (("A: reads it as meant", list(R.PANEL)),
                     ("B: reads it as shorter",
                      [R.Rater(a, reads="shorter") for a in R.CAREFUL])):
    labels = R.RaterPanel(raters, seed=1).label(pairs)
    agree = np.mean([R.agreement(labels[i], labels[j]) for i in range(5)
                     for j in range(i + 1, 5)])
    right = (labels == true).mean(1)
    print(f"{name:23s}  {agree:9.3f}   {(R.majority(labels) == true).mean():14.3f}   "
          f"{right.min():.2f} to {right.max():.2f}")
