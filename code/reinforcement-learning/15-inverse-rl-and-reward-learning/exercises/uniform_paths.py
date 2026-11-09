"""Exercise 2: at w = 0 the model is uniform over paths, not over actions. Its counts, a random walk's, and the
probability of stepping into the goal from the cell above it."""
import numpy as np
from _load import load

np.set_printoptions(suppress=True)
ns = load("s04_maxent.py")
SIZE, NEXT, soft_policy, visitation = ns["SIZE"], ns["NEXT"], ns["soft_policy"], ns["visitation"]
phi = ns["features"](ns["make_map"](0))
starts = np.random.default_rng(0).choice(63, 20, replace=False)
uniform = np.full((ns["HORIZON"], SIZE * SIZE, 4), 0.25)
soft = soft_policy(np.zeros(SIZE * SIZE))
for name, policy in (("random walk (uniform actions)", uniform), ("maximum entropy at w = 0", soft)):
    counts = visitation(policy, starts).sum(0) @ phi
    above = SIZE * SIZE - 1 - SIZE
    print(f"{name:30s}: counts {np.round(counts, 3)}, sum {counts.sum():.2f}; from the cell above the goal, "
          f"P(down) at t = 0: {policy[0, above, 1]:.1e}, at t = 28: {policy[28, above, 1]:.4f}")
print(f"twenty walks' worth of the second, as in the failure: "
      f"{np.round(20 * visitation(soft, starts).sum(0) @ phi, 2)}")
