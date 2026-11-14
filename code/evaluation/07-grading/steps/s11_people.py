import numpy as np
from describe import replies
from lab.raters import agreement, gold_split, kappa, majority, windows

test = replies(1000, seed=2)
truth = np.array([g == 3 for *_, g in test], dtype=np.int8)
rng = np.random.default_rng(0)
accuracy = (0.95, 0.92, 0.90, 0.88, 0.85)  # STAND-IN raters: right with these chances
labels = np.array([np.where(rng.random(1000) < a, truth, 1 - truth) for a in accuracy],
                  dtype=np.int8)
tired = rng.random(400) < 0.60  # rater 5 after item 600: right 60 times in 100
labels[4, 600:] = np.where(tired, truth[600:], 1 - truth[600:])
for i, row in enumerate(labels):
    print(f"rater {i + 1}  agrees with truth {agreement(row, truth):.3f}")
pairs = [kappa(labels[i], labels[k]) for i in range(5) for k in range(i + 1, 5)]
print(f"kappa between raters: {min(pairs):.3f} to {max(pairs):.3f}")
for n in (3, 5):
    print(f"majority of {n}: agrees with truth {agreement(majority(labels[:n]), truth):.3f}"
          f"  labels per item {n}")
gold = gold_split(1000, share=0.1)  # 100 items with a known answer, hidden in the batch
for i in (0, 4):
    print(f"rater {i + 1} on gold items, by 200 items:",
          " ".join(f"{a:.2f}" for _, a in windows(labels[i], truth, gold, 200, 200)))
