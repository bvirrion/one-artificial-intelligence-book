"""The denoiser's answers where the demonstrations split: 200 samples of the first action
at one start, grouped by the sign of their vertical speed."""
import numpy as np
import torch
from policies import trained
from pushtask import Task

policy = trained("diffusion", steps=6000)
image, state = Task(1000).observe()
g = torch.Generator().manual_seed(0)
v = policy.chunk(np.repeat(image[None], 200, 0), np.repeat(state[None], 200, 0), g)[:, 0]
for name, keep in (("up", v[:, 1] > 0), ("down", v[:, 1] <= 0)):
    m, s = v[keep].mean(0), v[keep].std(0)
    print(f"{name:4s}: {keep.mean():.0%} of samples, mean ({m[0]:+.2f}, {m[1]:+.2f}) m/s, "
          f"spread ({s[0]:.2f}, {s[1]:.2f})")
print(f"samples with |vertical speed| < 0.1 m/s: {np.mean(np.abs(v[:, 1]) < 0.1):.0%}")
