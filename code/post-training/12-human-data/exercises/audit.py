"""Weekend problem: a vendor's batch to audit. 3000 pairs, eight raters, every pair labelled by five of them; 200
gold questions whose answers the team settled. The vendor's report, then the audit's raw material per rater:
labels given, accuracy on the gold questions, the same in five windows of 600 items, and the share of labels that
pick the shorter reply.

With arguments, the audit itself: python audit.py 2 5 6 3@1500 drops raters 2, 5 and 6, and rater 3's labels from
item 1500 on, aggregates the rest by Dawid-Skene (flipped if it fails the gold questions), and estimates the
labels' accuracy on the gold questions with a 95 % Wilson interval. --truth also prints the real accuracy."""
import sys
from math import sqrt

import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

train, held = chapter_pairs(4)
pairs = (train + held + chapter_pairs(5)[0])[:3000]
true, N = R.truth(pairs), 3000
# The hidden batch: who is who is the problem's to find.
crowd = [R.Rater(0.86), R.Rater(0.82), R.Rater(0.5), R.Rater(0.84, drift_at=1800, drift_accuracy=0.55),
         R.Rater(0.8), R.Rater(0.93, reads="shorter"), R.Rater(0.92, reads="shorter"), R.Rater(0.78)]
full = R.RaterPanel(crowd, seed=8).label(pairs)
rng = np.random.default_rng(8)
labels = np.full_like(full, R.SKIP)
for i in range(N):  # five of the eight raters label each pair
    who = rng.choice(8, 5, replace=False)
    labels[who, i] = full[who, i]
gold = R.gold_split(N, 200 / N, seed=9)
duo = [(i, j) for i in range(8) for j in range(i + 1, 8)]
print(f"vendor's report: mean agreement {np.mean([R.agreement(labels[i], labels[j]) for i, j in duo]):.3f}, "
      f"every pair labelled 5 times")
differ = np.array([len(a) != len(b) for _, a, b, _ in pairs])
shorter_is_a = np.array([len(a) < len(b) for _, a, b, _ in pairs])
print("rater  labels  gold acc  gold acc by 600 items       picks shorter")
for r in range(8):
    parts = [[g for g in gold if w <= g < w + 600] for w in range(0, N, 600)]
    acc = [R.gold_accuracy(labels[r:r + 1], true, g)[0] for g in (gold, *parts)]
    given = differ & (labels[r] != R.SKIP)
    print(f"{r:5d}  {(labels[r] != R.SKIP).sum():6d}  {acc[0]:8.2f}  " + " ".join(f"{a:.2f}" for a in acc[1:])
          + f"  {(labels[r][given] == shorter_is_a[given]).mean():13.2f}")

args = [a for a in sys.argv[1:] if a != "--truth"]
if args:
    kept = labels.copy()
    for a in args:
        r, _, start = a.partition("@")
        kept[int(r), int(start or 0):] = R.SKIP
    em = R.dawid_skene(kept)[2].argmax(1)
    if (em[gold] == true[gold]).mean() < 0.5:
        em = 1 - em
    k, n, z = int((em[gold] == true[gold]).sum()), len(gold), 1.96
    centre = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    print(f"audit, dropping {' '.join(args)}: right on {k} of {n} gold questions, {k / n:.3f}, "
          f"95 % interval {centre - half:.3f} to {centre + half:.3f}")
    keep_all = R.dawid_skene(labels)[2].argmax(1)
    print(f"without dropping anyone: {(keep_all[gold] == true[gold]).mean():.3f} on the gold questions")
    if "--truth" in sys.argv:
        print(f"real accuracy on all 3000: audited {(em == true).mean():.3f}, without dropping anyone "
              f"{(keep_all == true).mean():.3f}, vendor's labels by majority {(R.majority(labels) == true).mean():.3f}")
