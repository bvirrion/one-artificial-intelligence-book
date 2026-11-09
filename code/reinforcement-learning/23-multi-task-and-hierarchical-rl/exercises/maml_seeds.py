"""Exercise 7: MAML and first-order MAML, three seeds each (about 2.5 minutes)."""
import numpy as np
from _load import load

ns = load("s11_first_order.py")
for name, second in (("MAML", True), ("first-order", False)):
    errors = np.array([[ns["evaluate"](ns["maml"](3000, seed=seed, create_graph=second), steps) for steps in (1, 10)]
                       for seed in range(3)])
    print(f"{name:11s}: after 1 step {np.round(errors[:, 0], 3)}, mean {errors[:, 0].mean():.3f}; after 10 steps "
          f"{np.round(errors[:, 1], 3)}, mean {errors[:, 1].mean():.3f}")
