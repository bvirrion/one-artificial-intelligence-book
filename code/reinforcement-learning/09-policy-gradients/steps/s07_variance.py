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


def train(seed, weigh=weights, steps=STEPS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    opt = torch.optim.Adam(policy.parameters(), lr=0.01)
    used, curve = 0, []
    while used < steps:
        s, a, r, alive = rollout(policy, rng)
        used += int(alive.sum())
        g = torch.as_tensor(weigh(r)[alive], dtype=torch.float32)
        logits = policy(torch.as_tensor(s[alive], dtype=torch.float32))
        logp = torch.log_softmax(logits, dim=1).gather(1, torch.as_tensor(a[alive])[:, None])[:, 0]
        loss = -(logp * g).sum() / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append((used, loss.item(), alive.sum() / BATCH))
    return policy, np.array(curve)


def gradient(policy, s, a, w):
    """The gradient of sum(log pi(a|s) * w) / BATCH, flattened into one vector."""
    logp = torch.log_softmax(policy(torch.as_tensor(s, dtype=torch.float32)), dim=1)
    chosen = logp.gather(1, torch.as_tensor(a)[:, None])[:, 0]
    grads = torch.autograd.grad((chosen * torch.as_tensor(w, dtype=torch.float32)).sum() / BATCH,
                                list(policy.parameters()))
    return torch.cat([g.flatten() for g in grads]).numpy()


def fit_value(policy, rng, batches=20):
    """A small network regressed on the reward-to-go: a baseline that depends on the state only."""
    data = [rollout(policy, rng) for _ in range(batches)]
    s = torch.as_tensor(np.concatenate([b[0][b[3]] for b in data]), dtype=torch.float32)
    g = torch.as_tensor(np.concatenate([discounted(b[2])[b[3]] for b in data]), dtype=torch.float32)
    value = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.Adam(value.parameters(), lr=0.01)
    for _ in range(500):
        loss = ((value(s)[:, 0] - g) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lambda x: value(torch.as_tensor(x, dtype=torch.float32))[:, 0].detach().numpy(), float(g.mean())


def estimates(seed, batches=40):
    """Four estimators on the same batches, at a policy frozen after 20,000 moves of training."""
    policy, _ = train(seed, steps=20000)
    rng = np.random.default_rng(seed + 100)
    value, mean_return = fit_value(policy, rng)
    rows = {"whole return": [], "reward-to-go": [], "minus a constant": [], "minus b(s)": []}
    for _ in range(batches):
        s, a, r, alive = rollout(policy, rng)
        s, a, whole, to_go = s[alive], a[alive], weights(r)[alive], discounted(r)[alive]
        for name, w in zip(rows, (whole, to_go, to_go - mean_return, to_go - value(s)), strict=True):
            rows[name].append(gradient(policy, s, a, w))
    return {name: np.array(g) for name, g in rows.items()}


print("total variance of the gradient estimate, relative to the whole return; 40 batches of 8 episodes")
print("and the gap between each estimator's mean and the whole return's, in standard errors")
ratios, gaps = {}, {}
for seed in range(5):
    rows = estimates(seed)
    base = rows["whole return"]
    for name, g in rows.items():
        ratios.setdefault(name, []).append(g.var(axis=0).sum() / base.var(axis=0).sum())
        diff = g - base
        u = base.mean(axis=0) / np.linalg.norm(base.mean(axis=0))
        gaps.setdefault(name, []).append((diff @ u).mean() / ((diff @ u).std() / np.sqrt(len(g)) + 1e-12))
for name in ratios:
    print(f"{name:17s} variance " + " ".join(f"{x:5.2f}" for x in ratios[name])
          + "   gap " + " ".join(f"{x:5.1f}" for x in gaps[name]))
