import numpy as np
import torch
from lab.rl_control import VecCartPole
from torch import nn

ENVS, T, GAMMA, STEPS = 16, 16, 0.99, 150000


def returns_to_go(rewards, next_values, terminated, ends):
    """T x N. G[t] = r[t] + GAMMA * G[t + 1] inside the window. At the window's end, or where an episode
    ended, bootstrap from V of the true next state instead, and from nothing if the episode terminated."""
    g = np.zeros_like(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        ahead = next_values[t] if t == len(rewards) - 1 else np.where(ends[t], next_values[t], g[t + 1])
        g[t] = rewards[t] + GAMMA * (1 - terminated[t - 1]) * ahead  # the mask of the step before
    return g


def rollout(env, obs, actor, rng):
    """T steps of ENVS carts. Returns arrays of shape T x N, and where each episode that ended ended."""
    states, actions, rewards, finals, terminated, ends = [], [], [], [], [], []
    for _ in range(T):
        with torch.no_grad():
            p = torch.softmax(actor(torch.as_tensor(obs, dtype=torch.float32)), dim=1)[:, 1].numpy()
        a = (rng.random(ENVS) < p).astype(int)
        nxt, r, term, trunc, info = env.step(a)
        for x, y in zip((states, actions, rewards, finals, terminated, ends),
                        (obs, a, r, info["final_obs"], term, term | trunc), strict=True):
            x.append(y)
        obs = nxt
    return obs, [np.array(x) for x in (states, actions, rewards, finals, terminated, ends)]


def train(seed, steps=STEPS):
    """The actor and the critic are separate networks with their own learning rates."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = VecCartPole(ENVS, seed)
    actor = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
    critic = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam([{"params": actor.parameters(), "lr": 1e-3}, {"params": critic.parameters(), "lr": 1e-2}])
    obs, length, curve = env.reset(), np.zeros(ENVS, int), []
    for used in range(T * ENVS, steps + 1, T * ENVS):
        obs, (s, a, r, finals, terminated, ends) = rollout(env, obs, actor, rng)
        for t in range(T):  # bookkeeping: the length of every episode that ended
            length += 1
            curve += [(used, n) for n in length[ends[t]]]
            length[ends[t]] = 0
        with torch.no_grad():
            next_values = critic(torch.as_tensor(finals, dtype=torch.float32))[..., 0].numpy()
        g = torch.as_tensor(returns_to_go(r, next_values, terminated, ends), dtype=torch.float32)
        x = torch.as_tensor(s, dtype=torch.float32)
        dist = torch.distributions.Categorical(logits=actor(x))
        value = critic(x)[..., 0]
        advantage = (g - value).detach()
        loss = (-(dist.log_prob(torch.as_tensor(a)) * advantage).mean() + 0.5 * ((g - value) ** 2).mean()
                - 0.01 * dist.entropy().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return np.array(curve)


def scores(curve):
    """Mean episode length in each block of 10,000 moves: averaged over the blocks (the area), and the last."""
    blocks = [curve[(curve[:, 0] > k) & (curve[:, 0] <= k + 10000), 1].mean() for k in range(0, STEPS, 10000)]
    return np.mean(blocks), blocks[-1]


print("A2C on 16 carts, 16-move windows, 150,000 moves; 5 seeds")
rows = np.array([scores(train(seed)) for seed in range(5)])
print("area: mean over the 15 blocks         " + "  ".join(f"{x:6.1f}" for x in rows[:, 0]))
print("last block                             " + "  ".join(f"{x:6.1f}" for x in rows[:, 1]))
