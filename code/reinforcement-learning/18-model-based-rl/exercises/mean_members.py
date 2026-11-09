"""Exercise 6: the three ways of scoring a plan with s09's ensemble, on its cautious data: one member, the mean over
members, the worst member."""
import numpy as np
import torch
from _load import load

ns = load("s09_exploit.py")
rng = np.random.default_rng(0)
torch.manual_seed(0)
train = ns["collect"](1, rng, act=lambda o: rng.uniform(-0.3, 0.3, 1))
models = ns["ensemble"](train, rng)
planners = {"one model": lambda o, s: ns["score"](ns["model_step"](models[0]), o, s),
            "mean of members": ns["members_step"](models, "mean"), "worst member": ns["members_step"](models, "min")}
for name, scorer in planners.items():
    runs = [ns["watched_episode"](scorer, seed, rng) for seed in ns["STARTS"]]
    imagined, real = np.concatenate([r[0] for r in runs]), np.concatenate([r[1] for r in runs])
    print(f"{name:15s}: mean return {np.mean([r[2] for r in runs]):7.1f}; imagined {imagined.mean():6.1f}, got "
          f"{real.mean():6.1f}; over by more than 20 in {(imagined - real > 20).mean():.0%} of steps")
