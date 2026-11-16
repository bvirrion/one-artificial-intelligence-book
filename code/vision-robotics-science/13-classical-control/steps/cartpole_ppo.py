"""The cart-pole policy of Book 4, chapter 13, retrained here once and cached: PPO on eight
CartPoles for 300,000 steps, two hidden layers of 64 with tanh, pushes of +-10 N.

Run as a script by `policy()` through lab.runcache; the stem fingerprints this file."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab.rl_control import CartPole, VecCartPole
from lab.rl_ppo import PPOConfig, gae, ppo_update
from lab.runcache import atomic_json, atomic_save, cached_run, fingerprint
from torch import nn

ENVS, T, GAMMA, LAM = 8, 128, 0.99, 0.95
STEPS, LR, SEED = 300_000, 2.5e-4, 0
SCALE = 1 - GAMMA


def layer(inputs, outputs, gain):
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return linear


class Agent(nn.Module):
    def __init__(self, obs_dim=4, n_actions=2):
        super().__init__()

        def body():
            return [layer(obs_dim, 64, np.sqrt(2)), nn.Tanh(), layer(64, 64, np.sqrt(2)), nn.Tanh()]
        self.actor = nn.Sequential(*body(), layer(64, n_actions, 0.01))
        self.critic = nn.Sequential(*body(), layer(64, 1, 1.0))

    def policy(self, x):
        return torch.distributions.Categorical(logits=self.actor(x))

    def value(self, x):
        return self.critic(x)[..., 0]

    def act(self, obs):
        """The most likely push, 0 (left) or 1 (right), for one observation."""
        with torch.no_grad():
            return int(self.actor(torch.as_tensor(obs, dtype=torch.float32)).argmax())


def rollout(agent, env, obs):
    cols = {k: [] for k in ("obs", "actions", "logp", "values", "rewards", "terminated", "ends", "next_values")}
    for _ in range(T):
        x = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            dist = agent.policy(x)
            a = dist.sample()
            cols["logp"].append(dist.log_prob(a))
            cols["values"].append(agent.value(x))
        obs, r, terminated, truncated, info = env.step(a.numpy())
        with torch.no_grad():
            cols["next_values"].append(agent.value(torch.as_tensor(info["final_obs"], dtype=torch.float32)))
        cols["obs"].append(x)
        cols["actions"].append(a)
        cols["rewards"].append(torch.as_tensor(r, dtype=torch.float32) * SCALE)
        cols["terminated"].append(torch.as_tensor(terminated))
        cols["ends"].append(torch.as_tensor(terminated | truncated))
    return obs, {k: torch.stack(v) for k, v in cols.items()}


def greedy_return(agent, seed, episodes=20):
    env, total = CartPole(), 0.0
    for e in range(episodes):
        obs, over = env.reset(seed * 1000 + e), False
        while not over:
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
            total, over = total + reward, terminated or truncated
    return total / episodes


def _stem():
    return f"vrs-ctrl-ppo-{fingerprint(Path(__file__), torch.__version__)}"


def _train():
    torch.manual_seed(SEED)
    start = time.perf_counter()
    agent, env, cfg = Agent(), VecCartPole(ENVS, SEED), PPOConfig()
    optimiser = torch.optim.Adam(agent.parameters(), lr=LR, eps=1e-5)
    obs, rollouts = env.reset(), STEPS // (ENVS * T)
    for i in range(rollouts):
        optimiser.param_groups[0]["lr"] = LR * (1 - i / rollouts)
        obs, batch = rollout(agent, env, obs)
        batch["advantages"], batch["returns"] = gae(batch["rewards"], batch["values"], batch["next_values"],
                                                    batch["terminated"], batch["ends"], GAMMA, LAM)
        ppo_update(agent.policy, agent.value, {k: v.flatten(0, 1) for k, v in batch.items()}, optimiser, cfg)
    report = {"seconds": time.perf_counter() - start, "greedy": greedy_return(agent, SEED, 100)}
    from lab.runcache import cache_dir
    atomic_save(agent.state_dict(), cache_dir() / f"{_stem()}.pt")
    atomic_json(report, cache_dir() / f"{_stem()}.json")


def policy():
    """The trained agent, from the cache (trained first if absent), with .seconds and .greedy."""
    cache = cached_run(_stem(), [sys.executable, __file__])
    agent = Agent()
    agent.load_state_dict(torch.load(cache / f"{_stem()}.pt", weights_only=True))
    report = json.loads((cache / f"{_stem()}.json").read_text(encoding="utf8"))
    agent.seconds, agent.greedy = report["seconds"], report["greedy"]
    return agent.eval()


if __name__ == "__main__":
    _train()
