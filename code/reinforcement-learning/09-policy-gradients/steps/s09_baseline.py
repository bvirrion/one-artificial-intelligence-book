import numpy as np
import torch
from lab.rl_control import CartPole
from torch import nn

GAMMA, BATCH, STEPS = 1.0, 8, 100000


def rollout(policy, rng):
    """BATCH whole episodes, stepped together. Arrays are (time, episode); alive marks the real moves."""
    envs = [CartPole() for _ in range(BATCH)]
    obs = np.array([env.reset(int(rng.integers(2**31))) for env in envs])
    alive = np.ones(BATCH, bool)
    states, actions, rewards, masks = [], [], [], []
    while alive.any():
        with torch.no_grad():
            probs = torch.softmax(policy(torch.as_tensor(obs, dtype=torch.float32)), dim=1).numpy()
        a = (rng.random(BATCH) < probs[:, 1]).astype(int)
        states.append(obs.copy())
        actions.append(a)
        masks.append(alive.copy())
        r = np.zeros(BATCH)
        for i in np.flatnonzero(alive):
            obs[i], r[i], terminated, truncated, _ = envs[i].step(a[i])
            alive[i] = not (terminated or truncated)
        rewards.append(r)
    return np.array(states), np.array(actions), np.array(rewards), np.array(masks)


def discounted(rewards):
    """G[t] = r[t] + GAMMA * G[t + 1], for each episode."""
    g, running = np.zeros_like(rewards), np.zeros(rewards.shape[1])
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + GAMMA * running
        g[t] = running
    return g


def weights(rewards):
    """The plainest estimator: every action is weighted by its episode's whole return."""
    return np.broadcast_to(discounted(rewards)[0], rewards.shape)


def train(seed, weigh=weights, steps=STEPS, baseline=False):
    """With baseline, a value network learns the reward-to-go, in hundreds of moves, and is subtracted."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    opt = torch.optim.Adam(policy.parameters(), lr=0.01)
    value = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
    value_opt = torch.optim.Adam(value.parameters(), lr=0.01)
    used, curve = 0, []
    while used < steps:
        s, a, r, alive = rollout(policy, rng)
        used += int(alive.sum())
        g = torch.as_tensor(weigh(r)[alive], dtype=torch.float32)
        x = torch.as_tensor(s[alive], dtype=torch.float32)
        if baseline:
            target = g / 100
            with torch.no_grad():
                g = g - 100 * value(x)[:, 0]
            for _ in range(20):
                value_loss = ((value(x)[:, 0] - target) ** 2).mean()
                value_opt.zero_grad()
                value_loss.backward()
                value_opt.step()
        logits = policy(x)
        logp = torch.log_softmax(logits, dim=1).gather(1, torch.as_tensor(a[alive])[:, None])[:, 0]
        loss = -(logp * g).sum() / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append((used, loss.item(), alive.sum() / BATCH))
    return np.array(curve)


def to_go(rewards):
    return discounted(rewards)


def final(curve):
    """Mean moves per episode over the last 10 batches."""
    return curve[-10:, 2].mean()


print("mean moves per episode over the last 10 batches, 5 seeds, 100,000 moves each")
for name, weigh, baseline in (("whole return", weights, False), ("reward-to-go minus b(s)", to_go, True)):
    print(f"{name:24s}" + " ".join(f"{final(train(seed, weigh, baseline=baseline)):6.1f}" for seed in range(5)))
