"""Exercise 8: does the clip keep the ratio inside [0.8, 1.2]? s09's PPO, seed 0, 20 batches."""
from pathlib import Path

import numpy as np
import torch

names = {}
text = (Path(__file__).resolve().parents[1] / "steps/s09_ppo.py").read_text(encoding="utf8")
exec(text[:text.index("\nprint(")], names)
actor, critic = names["nets"](0)
env, rng = names["VecCartPole"](names["ENVS"], 0), np.random.default_rng(0)
obs, worst = env.reset(), []
for _ in range(20):
    obs, b = names["batch"](env, obs, actor, critic, rng)
    old_logp = torch.log_softmax(actor(b["x"]), 1).gather(1, b["a"][:, None])[:, 0].detach()
    env_obs = obs
    names["batch"], keep = (lambda *args, b=b, o=env_obs: (o, b)), names["batch"]  # train on exactly this batch
    names["train"](actor, critic, env, obs, rng, 1)
    names["batch"] = keep
    ratio = (torch.log_softmax(actor(b["x"]), 1).gather(1, b["a"][:, None])[:, 0] - old_logp).exp()
    worst.append((ratio.max().item(), ratio.min().item(), ((ratio - 1).abs() > 0.2).float().mean().item()))
w = np.array(worst)
print(f"after each batch's 40 steps: largest ratio {w[:, 0].min():.2f} to {w[:, 0].max():.2f}, "
      f"smallest {w[:, 1].min():.2f} to {w[:, 1].max():.2f}; "
      f"share outside [0.8, 1.2] {w[:, 2].min():.3f} to {w[:, 2].max():.3f}")
