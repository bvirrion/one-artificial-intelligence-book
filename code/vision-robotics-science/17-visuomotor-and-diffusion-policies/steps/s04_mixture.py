"""Two modes instead of one mean: a mixture of two Gaussians as the head, trained by
negative log-likelihood; at test time a mode is drawn by its weight and its mean is used."""
import numpy as np
import torch
from policies import demos, trained
from pushtask import Task
from rollout import evaluate

policy = trained("mixture", steps=3000)
run = evaluate(policy, range(1000, 1050))
miss = run.block - Task(0).target
short, past = ~run.hit & (miss < -0.03), ~run.hit & (miss > 0.03)
print(f"success {run.success.mean():.0%}, hit the obstacle {run.hit.mean():.0%}, "
      f"stopped short {short.mean():.0%}, pushed past {past.mean():.0%}")
obs = [Task(seed).observe() for seed in range(1000, 1050)]
with torch.no_grad():
    f = policy.encoder(torch.tensor(np.stack([o[0] for o in obs])),
                       torch.tensor(np.stack([o[1] for o in obs])))
    logits, means, _ = policy.mixture(f)
up = (means[:, :, 1] > 0).float()                       # which mode goes up, per start
w_up = (logits.softmax(-1) * up).sum(1)
_, _, _, sides, episodes = demos()
over = np.mean(sides[np.r_[True, np.diff(episodes) != 0]] > 0)
print(f"weight of the upward mode at the first decision: {w_up.mean():.2f} on average, "
      f"from {w_up.min():.2f} to {w_up.max():.2f}")
print(f"demonstrations going over: {over:.2f}")
