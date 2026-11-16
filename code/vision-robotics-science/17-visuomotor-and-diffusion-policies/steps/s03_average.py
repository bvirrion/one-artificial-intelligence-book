"""What the regressor does where the demonstrations split: its first action on the 50 test
starts, against the demonstrator's first action going over and going under; and the same
for the regressors of two more training seeds."""
import numpy as np
from policies import trained
from pushtask import Task, demonstrate

obs = [Task(seed).observe() for seed in range(1000, 1050)]
images, states = np.stack([o[0] for o in obs]), np.stack([o[1] for o in obs])
for side, name in ((1, "over"), (-1, "under")):
    v = np.mean([demonstrate(seed, side)[3][0] for seed in range(1000, 1010)], 0)
    print(f"demonstrator, {name:5s}: ({v[0]:+.2f}, {v[1]:+.2f}) m/s")
for seed in (0, 1, 2):
    v = trained("regress", seed=seed, steps=3000).chunk(images, states, None)[:, 0]
    m = v.mean(0)
    print(f"regressor, seed {seed}: ({m[0]:+.2f}, {m[1]:+.2f}) m/s on average; "
          f"vertical speed from {v[:, 1].min():+.2f} to {v[:, 1].max():+.2f}")
