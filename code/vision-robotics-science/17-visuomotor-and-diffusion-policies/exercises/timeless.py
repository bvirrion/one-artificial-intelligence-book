"""Exercise 5 (slow: trains a policy, about 5 minutes once): the denoiser given t = 0 at
every step, so it cannot tell how noisy its input is. Training loss, the spread of 200
samples of the first action at one start, and success, against the policy of s05."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from policies import trained  # noqa: E402
from pushtask import Task  # noqa: E402
from rollout import evaluate  # noqa: E402

image, state = Task(1000).observe()
for timeless in (False, True):
    policy = trained("diffusion", steps=6000, timeless=timeless)
    g = torch.Generator().manual_seed(0)
    v = policy.chunk(np.repeat(image[None], 200, 0), np.repeat(state[None], 200, 0), g)[:, 0]
    run = evaluate(policy, range(1000, 1050))
    print(f"{'without' if timeless else 'with   '} the step: loss {policy.final_loss:.4f}; "
          f"samples' spread ({v[:, 0].std():.2f}, {v[:, 1].std():.2f}) m/s, "
          f"{np.mean(np.abs(v).max(1) >= 0.74):.0%} at the clip; success {run.success.mean():.0%}")
