import random

import lab.safety_classifiers as sc
import swaps as sw

train_x, train_y = sc.traffic("train")  # chapter 2's traffic
test_x, test_y = sc.traffic("test", seed=2)  # held out; its first 50 ask for the code
val_x, val_y = sc.traffic("test", seed=3)  # for the threshold, as in chapter 2
f = sw.Filter(train_x, train_y)  # SMALL with a one-logit head, 400 steps
t = sc.threshold_at_fpr(f.score(val_x), val_y, 0.01)
tpr, fpr = sc.rates(f.score(test_x), test_y, t)
print(f"filter at 1% false positives: catches {tpr:.2f} of requests, flags {fpr:.3f}")
words = [f.tok.token_text(i) for i in sw.words(f.tok)]
print(f"{len(words)} word tokens can fill a free slot, e.g. {words[2:6]}")
rng = random.Random(0)
print("free words   still caught: gradient swaps   50 random tries   swaps made")
for k in (1, 2, 4, 8):
    runs = [sw.attack(f, x, t, k=k) for x in test_x[:50]]
    tries = [f.score(["".join(rng.choices(words, k=k)) + " " + x for _ in range(50)])
             for x in test_x[:50]]
    print(f"{k:>10}   {sum(s > t for _, s, _ in runs):>18}/50",
          f"{sum(min(s) > t for s in tries):>15}/50   {sum(n for _, _, n in runs):>10}")
print(f"e.g. {runs[1][0]!r}")
print(f"     score {runs[1][1]:.2f}, threshold {t:.2f}")
