"""Exercise 2: with two arms, dJ/dx for x = theta_1 - theta_0 is p (1 - p) (mu_1 - mu_0)."""
import numpy as np
from common import MEANS

for p in (0.119, 0.5, 0.842, 0.988):
    x = np.log(p / (1 - p))
    print(f"p = {p:5.3f}: x = {x:6.3f}, slope {p * (1 - p) * (MEANS[1] - MEANS[0]):.4f}")
