import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

# Six batches of the same 2000 pairs, each with one of the chapter's problems, and what a team
# can compute without the truth: mean agreement and kappa over the 10 pairs of raters,
# Dawid-Skene's mean estimated accuracy, the worst rater's accuracy on the 100 gold questions,
# the majority label's accuracy on them, and the share of labels that pick the shorter reply.
# Last, the majority's real accuracy, which no dashboard has.
pairs, _ = chapter_pairs(1)
true, gold = R.truth(pairs), R.gold_split(len(pairs), 0.05, seed=3)
differ = np.array([len(a) != len(b) for _, a, b, _ in pairs])
shorter_is_a = np.array([len(a) < len(b) for _, a, b, _ in pairs])
batches = {
    "clean": (R.PANEL, None),
    "misread guideline": ([R.Rater(a, reads="shorter") for a in R.CAREFUL], None),
    "a spammer": ([0.9, 0.85, 0.8, 0.75, 0.5], None),
    "a drifter": ([0.9, 0.85, 0.8, R.Rater(0.85, drift_at=1200, drift_accuracy=0.55), 0.7],
                  None),
    "new guideline at 1000": (R.PANEL, 1000),
    "most below chance": ([0.9, 0.85, 0.2, 0.2, 0.15], None),
}
print("batch                  agree  kappa  DS est.  worst rater  majority   picks     "
      "majority right")
print("                                              on gold      on gold    shorter   (the "
      "truth)")
for name, (raters, version_at) in batches.items():
    labels = R.RaterPanel(raters, seed=1).label(pairs, version_at=version_at)
    duo = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    agree = np.mean([R.agreement(labels[i], labels[j]) for i, j in duo])
    kap = np.mean([R.kappa(labels[i], labels[j]) for i, j in duo])
    est = R.estimated_accuracy(*R.dawid_skene(labels)[:2]).mean()
    vote = R.majority(labels)
    print(f"{name:21s}  {agree:5.2f}  {kap:5.2f}  {est:7.2f}  "
          f"{R.gold_accuracy(labels, true, gold).min():11.2f}"
          f"  {(vote[gold] == true[gold]).mean():8.2f}  "
          f"{(labels[:, differ] == shorter_is_a[differ]).mean():7.2f}"
          f"     {(vote == true).mean():.3f}")
