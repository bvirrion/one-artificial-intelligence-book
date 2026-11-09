import numpy as np
import torch
from lab.rl_control import CartPole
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


def train(seed, steps=10000):
    """Q-learning with a network: one update per move, from that move alone."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    env = CartPole()
    s = env.reset(seed)
    probe = torch.zeros(4)
    moves, last = [], float(net(probe).max().detach())
    jumps = []
    for t in range(1, steps + 1):
        a = int(rng.integers(2)) if rng.random() < explore_rate(t) else greedy(net, s)
        s2, r, terminated, truncated, _ = env.step(a)
        x, x2 = torch.as_tensor(s, dtype=torch.float32), torch.as_tensor(s2, dtype=torch.float32)
        with torch.no_grad():
            target = r + GAMMA * (1 - terminated) * net(x2).max()
        loss = nn.functional.smooth_l1_loss(net(x)[a], target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        now = float(net(probe).max().detach())
        moves.append(np.concatenate([s, s2]))
        jumps.append(abs(now - last))
        last = now
        s = env.reset() if terminated or truncated else s2
    return np.array(moves), np.array(jumps), last


print("seed  correlation of s and s', per number   median |change of Q| per update   Q at the end")
for seed in range(5):
    moves, jumps, last = train(seed)
    corr = [float(np.corrcoef(moves[:, i], moves[:, 4 + i])[0, 1]) for i in range(4)]
    print(seed, " ".join(f"{c:.3f}" for c in corr), f"  {np.median(jumps):.3f}   {last:.2f}")
