"""Exercise 6: the Pendulum agent evaluated with the training statistics, with fresh ones, and updating them."""
import copy

import numpy as np
import torch
from _load import load
from lab.rl_control import MAX_TORQUE, Pendulum

ns = load("s10_pendulum.py")


def evaluate(agent, norm, seed, update, episodes=20):
    env, total = Pendulum(), 0.0
    for e in range(episodes):
        obs, over = env.reset(seed * 1000 + e), False
        while not over:
            if update:
                norm.update(obs[None])
            with torch.no_grad():
                a = agent.actor(norm(obs)).clamp(-1, 1).numpy()
            obs, reward, terminated, truncated, _ = env.step(MAX_TORQUE * a)
            total, over = total + reward, terminated or truncated
    return total / episodes


for seed in range(3):
    agent, norm, _ = ns["train"](seed)
    fresh = ns["Normaliser"](3)
    print(f"seed {seed}: training statistics {evaluate(agent, norm, seed, False):7.1f}  "
          f"fresh ones {evaluate(agent, fresh, seed, False):7.1f}  "
          f"fresh, updated as it plays {evaluate(agent, ns['Normaliser'](3), seed, True):7.1f}  "
          f"training ones, updated {evaluate(agent, copy.deepcopy(norm), seed, True):7.1f}  "
          f"mean {np.round(norm.mean, 2)} sd {np.round(np.sqrt(norm.var), 2)}")
