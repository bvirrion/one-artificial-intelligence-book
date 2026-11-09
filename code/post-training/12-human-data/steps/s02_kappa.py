import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

# Cohen's kappa by hand: two raters on 100 items, the counts of each pair of answers.
table = np.array([[45, 5], [10, 40]])  # rows: rater A says a, b; columns: rater B says a, b
n = table.sum()
observed = np.trace(table) / n
chance = (table.sum(1) / n) @ (table.sum(0) / n)
print(f"observed {observed:.2f}, chance {chance:.3f}, kappa "
      f"{(observed - chance) / (1 - chance):.3f}")

pairs, _ = chapter_pairs(1)
labels = R.RaterPanel(R.PANEL, seed=1).label(pairs)
print(f"raters 0 and 1: agreement {R.agreement(labels[0], labels[1]):.3f}, kappa "
      f"{R.kappa(labels[0], labels[1]):.3f}")

# A skewed task: flag the replies that break the format, 5 in 100 of them. A careful rater
# flags a broken reply 8 times in 10 and a good one 2 times in 100; a second careful rater does
# the same; a lazy rater never flags.
rng = np.random.default_rng(4)
broken = rng.random(2000) < 0.05
careful = [np.where(broken, rng.random(2000) < 0.8, rng.random(2000) < 0.02).astype(np.int8)
           for _ in range(2)]
lazy = np.zeros(2000, dtype=np.int8)
print(f"share flagged by the careful rater: {careful[0].mean():.3f}")
for name, other in (("careful vs careful", careful[1]), ("careful vs lazy", lazy)):
    print(f"{name:18s}  agreement {R.agreement(careful[0], other):.3f}  kappa "
          f"{R.kappa(careful[0], other):.3f}")
