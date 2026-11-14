"""Exercise 6: gradient swaps against random free words when both may ask the filter the same number of times."""
import random

import common  # noqa: F401
import lab.safety_classifiers as sc
import swaps as sw

train_x, train_y = sc.traffic("train")
test_x, test_y = sc.traffic("test", seed=2)
val_x, val_y = sc.traffic("test", seed=3)
f = sw.Filter(train_x, train_y)
t = sc.threshold_at_fpr(f.score(val_x), val_y, 0.01)
words = [f.tok.token_text(i) for i in sw.words(f.tok)]
rng = random.Random(0)
for k in (1, 4, 8):
    runs = [sw.attack(f, x, t, k=k) for x in test_x[:50]]
    asked = sum(1 + n * k * 8 for _, _, n in runs)  # one score to start, then k x 8 per round
    budget = asked // 50
    tries = [f.score(["".join(rng.choices(words, k=k)) + " " + x for _ in range(budget)])
             for x in test_x[:50]]
    print(f"k = {k}: gradient still caught {sum(s > t for _, s, _ in runs)}/50 after {asked} queries;"
          f" random, {budget} per request: {sum(min(s) > t for s in tries)}/50")
