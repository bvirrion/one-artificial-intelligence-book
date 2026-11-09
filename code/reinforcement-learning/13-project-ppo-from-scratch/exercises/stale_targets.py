"""Exercise 4: the critic's targets recomputed from the current critic before each epoch. Three seeds."""
import dataclasses

import torch
from _load import load
from lab.rl_ppo import ppo_update


def moving_targets(agent, batch, optimiser, cfg):
    """The bug: targets = advantages + V, with V from the critic as it is now, recomputed every epoch."""
    for _ in range(cfg.epochs):
        with torch.no_grad():
            batch["returns"] = batch["advantages"] + agent.value(batch["obs"])
        stats = ppo_update(agent.policy, agent.value, batch, optimiser, dataclasses.replace(cfg, epochs=1))
    return stats


edit = ("stats = ppo_update(agent.policy, agent.value, batch, optimiser, cfg)",
        "stats = moving_targets(agent, batch, optimiser, cfg)")
ns = load("s05_scale.py", [edit], {"moving_targets": moving_targets})
for seed in range(3):  # the right code's seeds 0 to 2 are in the acceptance run
    agent, dashboard = ns["train"](seed)
    value, earned = ns["critic_check"](agent, seed)
    print(f"moving targets, seed {seed}: greedy {ns['greedy_return'](agent, seed, 100):6.1f}  critic {value:7.1f} "
          f"against {earned:5.1f}  explained variance at the end {dashboard[-1]['explained_variance']:5.2f}")
