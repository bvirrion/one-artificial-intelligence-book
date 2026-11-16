"""Exercise 4: confident learning as the share of random flips grows (no review team)."""
import numpy as np
from labels import confident_flags, noisy_labels, out_of_fold, world

w, o, X = world()
train = (o.day < 240).to_numpy()
truth = o.is_fraud.to_numpy()[train]
for rate in (0.01, 0.03, 0.10):
    noisy, kind = noisy_labels(w, flip_rate=rate, team=False)
    y, k = noisy[train], kind[train]
    flag = confident_flags(out_of_fold(X[train], y), y)
    wrong = y != truth
    print(f"flips {rate:4.0%}: wrong labels {wrong.sum():6,}, flags {flag.sum():6,}, "
          f"precision {wrong[flag].mean():.1%}, recall {flag[wrong].mean():.1%}, "
          f"flips found {flag[k == 'random flip'].mean():.1%}")
    fraud_flipped = (k == "random flip") & (truth == 1)
    print(f"           true frauds flipped to good: {fraud_flipped.sum():,}, "
          f"found {flag[fraud_flipped].mean():.1%}; base rate {np.mean(y):.2%}")
