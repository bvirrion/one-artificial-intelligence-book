"""Exercise 7: one confusion matrix per rater, or one per kind of item? Five crowd raters right 0.9 of the time on
one-digit sums and 0.35 on two-digit ones (they misread the hard items the same way), against Dawid-Skene on all
items and Dawid-Skene run separately on each kind, with and without a check on 50 gold questions per kind."""
import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

pairs, _ = chapter_pairs(1)
true, hard = R.truth(pairs), R.is_hard(pairs)
labels = R.RaterPanel([R.Rater(a, hard=h) for a, h in zip((0.92, 0.9, 0.9, 0.88, 0.85), (0.4, 0.35, 0.35, 0.3, 0.3),
                                                          strict=True)], seed=1).label(pairs)
rng = np.random.default_rng(2)


def score(lab):
    return f"{(lab == true).mean():.3f} (hard {(lab[hard] == true[hard]).mean():.3f}, easy " \
           f"{(lab[~hard] == true[~hard]).mean():.3f})"


print("majority             ", score(R.majority(labels)))
print("Dawid-Skene, one     ", score(R.dawid_skene(labels)[2].argmax(1)))
split, checked = np.empty(len(true), dtype=int), np.empty(len(true), dtype=int)
for kind in (hard, ~hard):
    idx = np.flatnonzero(kind)
    em = R.dawid_skene(labels[:, idx])[2].argmax(1)
    split[idx] = em
    gold = rng.choice(len(idx), 50, replace=False)
    checked[idx] = em if (em[gold] == true[idx][gold]).mean() >= 0.5 else 1 - em
print("Dawid-Skene, per kind", score(split))
print("  and a gold check   ", score(checked))
