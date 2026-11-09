import copy

import numpy as np
import torch
from lab.rl_control import CartPole
from lab.rl_replay import ReplayBuffer
from lab.rl_stats import bootstrap_ci, iqm, run_seeds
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


def train(seed, steps=15000, replay=True, target_net=True):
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
    return curve


print("replay target   last 5 checks: IQM [95% interval]   best check: IQM   (5 seeds, 15000 moves)")
bands = []
for replay in (True, False):
    for target_net in (True, False):
        curves = run_seeds(lambda seed, r=replay, n=target_net: train(seed, replay=r, target_net=n), range(5))
        last = [float(np.mean(c[-5:])) for c in curves]
        best = [max(c) for c in curves]
        low, high = bootstrap_ci(last, iqm)
        print(f"{replay!s:6s} {target_net!s:6s}  {iqm(last):7.1f} [{low:.1f}, {high:.1f}]   {iqm(best):7.1f}")
        bands.append((replay, target_net, np.percentile(curves, [0, 50, 100], axis=0)))
print("every 1000 moves: lowest, median, highest")
for replay, target_net, band in bands:
    for name, row in zip(("lowest", "median", "highest"), band, strict=True):
        print(f"{replay!s:6s} {target_net!s:6s} {name:8s}" + " ".join(f"{x:.0f}" for x in row))
