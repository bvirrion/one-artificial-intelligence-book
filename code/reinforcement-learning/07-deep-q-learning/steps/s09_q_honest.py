import copy

import numpy as np
import torch
from lab.rl_control import CartPole
from lab.rl_replay import ReplayBuffer
from torch import nn

GAMMA = 0.99


def make_net():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


def greedy(net, s):
    with torch.no_grad():
        return int(net(torch.as_tensor(s, dtype=torch.float32)).argmax())


def score(net, episodes=5, seed=1000):
    """The mean return of the greedy policy, with no exploring, on separate episodes."""
    env, returns = CartPole(), []
    for i in range(episodes):
        s, total, over = env.reset(seed + i), 0.0, False
        while not over:
            s, r, terminated, truncated, _ = env.step(greedy(net, s))
            total += r
            over = terminated or truncated
        returns.append(total)
    return float(np.mean(returns))


def explore_rate(t):
    return max(0.05, 1 - 0.95 * t / 10000)


def train(seed, steps=15000, replay=True, target_net=True, watch=None):
    """Either part can be switched off. No replay means a batch of one, the newest move, every move."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net()
    frozen = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    env = CartPole()
    buffer = ReplayBuffer(20000, (4,), (), seed)
    s = env.reset(seed)
    curve = []
    for t in range(1, steps + 1):
        a = int(rng.integers(2)) if rng.random() < explore_rate(t) else greedy(net, s)
        s2, r, terminated, truncated, _ = env.step(a)
        buffer.add(s, a, r, s2, terminated)
        if not replay or (t % 2 == 0 and buffer.size >= 64):
            batch = buffer.sample(64) if replay else (buffer.s[[buffer.next - 1]], buffer.a[[buffer.next - 1]],
                                                      buffer.r[[buffer.next - 1]], buffer.s2[[buffer.next - 1]],
                                                      buffer.terminated[[buffer.next - 1]])
            xs, acts, rs, xs2, ends = (torch.as_tensor(v) for v in batch)
            with torch.no_grad():
                bootstrap = frozen if target_net else net
                target = rs + GAMMA * (1 - ends) * bootstrap(xs2).max(dim=1).values
            loss = nn.functional.smooth_l1_loss(net(xs).gather(1, acts[:, None])[:, 0], target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if t % 500 == 0:
            frozen.load_state_dict(net.state_dict())
        s = env.reset() if terminated or truncated else s2
        if t % 1000 == 0:
            curve.append(score(net))
            if watch is not None:
                watch(t, net, buffer)
    return curve


def measured(net, episodes=5, seed=1000):
    """Q at each visited state, against the discounted return that really followed it."""
    env = CartPole()
    estimate, actual = [], []
    for i in range(episodes):
        s, states, over = env.reset(seed + i), [], False
        while not over:
            a = greedy(net, s)
            states.append(s)
            s, _, terminated, truncated, _ = env.step(a)
            over = terminated or truncated
        g = np.zeros(len(states))
        running = float(net(torch.as_tensor(s, dtype=torch.float32)).max().detach()) if truncated else 0.0
        for k in range(len(states) - 1, -1, -1):
            running = 1.0 + GAMMA * running
            g[k] = running
        with torch.no_grad():
            q = net(torch.as_tensor(np.array(states), dtype=torch.float32)).max(dim=1).values.numpy()
        estimate.append(q.mean())
        actual.append(g.mean())
    return float(np.mean(estimate)), float(np.mean(actual))


print("moves   median of 5 seeds: Q, measured return, greedy return")
rows = {}


def watch(t, net, buffer):
    rows.setdefault(t, []).append((*measured(net), score(net)))


for seed in range(5):
    train(seed, watch=watch)
for t in (1000, 3000, 6000, 9000, 12000, 15000):
    q, actual, ret = np.median(rows[t], axis=0)
    print(f"{t:5d}  {q:7.1f}  {actual:7.1f}  {ret:7.1f}")
