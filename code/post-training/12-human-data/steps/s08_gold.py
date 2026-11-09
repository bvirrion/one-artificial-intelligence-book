import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

# Gold questions: 100 of the 2000 items (5 %) whose answer the team checked by hand, mixed in
# unmarked.
pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
gold = R.gold_split(len(pairs), 0.05, seed=3)

# 1. The spammer's panel: accuracy on the gold questions, against the truth on every item.
labels = R.RaterPanel([0.9, 0.85, 0.8, 0.75, 0.5], seed=1).label(pairs)
print("spammer panel, gold accuracy: ", np.round(R.gold_accuracy(labels, true, gold), 2))
print("               true accuracy: ", np.round((labels == true).mean(1), 2))

# 2. The inverted panel of s07: check Dawid-Skene's answer on the gold questions, and flip it
# if it fails them.
labels = R.RaterPanel([0.9, 0.85, 0.2, 0.2, 0.15], seed=1).label(pairs)
em = R.dawid_skene(labels)[2].argmax(1)
on_gold = (em[gold] == true[gold]).mean()
fixed = em if on_gold >= 0.5 else 1 - em
print(f"inverted panel: Dawid-Skene right on {on_gold:.2f} of gold questions; after the "
      "check, on "
      f"{(fixed == true).mean():.3f} of all items")

# 3. A rater who drifts: accuracy 0.85 until item 1200, then 0.55. Its gold accuracy in windows
# of 400 items.
labels = R.RaterPanel([0.9, 0.85, 0.8, R.Rater(0.85, drift_at=1200, drift_accuracy=0.55), 0.7],
                      seed=1).label(pairs)
print("drifter, gold accuracy by window (whole batch "
      f"{R.gold_accuracy(labels, true, gold)[3]:.2f}):")
for start, acc in R.windows(labels[3], true, gold, width=400, step=200):
    n = sum(start <= i < start + 400 for i in gold)
    print(f"  items {start:4d}-{start + 399:4d}: {acc:.2f} on {n} gold questions")
