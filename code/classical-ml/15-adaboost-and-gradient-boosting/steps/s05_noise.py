import numpy as np
from s01_stump import predict_stump, stump
from s03_rounds import disc

Xa, ya = disc(1000, 0)
Xb, yb = disc(5000, 1)
flipped = np.random.default_rng(2).random(len(ya)) < 0.1  # planted: one training label in ten is wrong
ya = np.where(flipped, -ya, ya)
w = np.ones(len(ya)) / len(ya)
f_train, f_test = np.zeros(len(ya)), np.zeros(len(yb))
print("rounds  weight on flipped rows  train error  test error")
for r in range(1, 1001):
    rule = stump(Xa, ya, w)
    alpha = 0.5 * np.log((1 - rule[0]) / rule[0])
    f_train += alpha * predict_stump(rule, Xa)
    f_test += alpha * predict_stump(rule, Xb)
    w = w * np.exp(-alpha * ya * predict_stump(rule, Xa))
    w = w / w.sum()
    if r in (1, 10, 50, 100, 200, 400, 1000):
        print(f"{r:6d} {w[flipped].sum():22.3f} {np.mean(np.sign(f_train) != ya):12.3f}"
              f" {np.mean(np.sign(f_test) != yb):11.3f}")
print(f"flipped rows: {flipped.sum()} of {len(ya)}")
