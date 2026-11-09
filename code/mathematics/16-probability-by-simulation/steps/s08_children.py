"""What you learned decides: two children."""
import numpy as np

rng = np.random.default_rng(6)
boy = rng.integers(2, size=(1_000_000, 2)) == 1
elder, younger = boy[:, 0], boy[:, 1]
both = elder & younger
print("told: at least one is a boy. P(both boys):", round(both[elder | younger].mean(), 4), " 1/3 =", round(1 / 3, 4))
print("told: the elder is a boy.    P(both boys):", round(both[elder].mean(), 4), " 1/2 = 0.5")
