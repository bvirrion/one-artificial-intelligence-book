"""Exercise 4, second part: does the denoiser keep the demonstrations' share of the two routes? 100
samples of the first action at each of the 50 test starts: the share going up."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from policies import demos, trained  # noqa: E402
from pushtask import Task  # noqa: E402

_, _, _, sides, episodes = demos()
print(f"demonstrations going over: {np.mean(sides[np.r_[True, np.diff(episodes) != 0]] > 0):.2f}")
g = torch.Generator().manual_seed(0)
for horizon in (1, 8):
    policy, shares = trained("diffusion", horizon=horizon, steps=6000), []
    for seed in range(1000, 1050):
        image, state = Task(seed).observe()
        v = policy.chunk(np.repeat(image[None], 100, 0), np.repeat(state[None], 100, 0), g)[:, 0]
        shares.append(np.mean(v[:, 1] > 0))
    shares = np.array(shares)
    print(f"predict {horizon}: share going up {shares.mean():.2f} on average, "
          f"from {shares.min():.2f} to {shares.max():.2f} across starts")
