import copy

import numpy as np
import torch
from lab.rl_control import Catch
from lab.rl_replay import ReplayBuffer
from lab.rl_stats import bootstrap_ci, iqm, run_seeds
from torch import nn


def make_net():
    return nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(192, 32), nn.ReLU(), nn.Linear(32, 3))


def greedy(net, s):
    with torch.no_grad():
        return int(net(torch.as_tensor(s, dtype=torch.float32)[None, None]).argmax())


def score(net, episodes=50, seed=1000):
    env, total = Catch(), 0.0
    for i in range(episodes):
        s, over = env.reset(seed + i), False
        while not over:
            s, r, terminated, truncated, _ = env.step(greedy(net, s))
            total += r
            over = terminated or truncated
    return total / episodes


def train(seed, steps=4000, replay=True, target_net=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net()
    frozen = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    env, buffer = Catch(), ReplayBuffer(5000, (10, 5), (), seed)
    s = env.reset(seed)
    curve = []
    for t in range(1, steps + 1):
        rate = max(0.05, 1 - 0.95 * t / 2000)
        a = int(rng.integers(3)) if rng.random() < rate else greedy(net, s)
        s2, r, terminated, truncated, _ = env.step(a)
        buffer.add(s, a, r, s2, terminated)
        if buffer.size >= 32:
            newest = [buffer.next - 1]
            batch = buffer.sample(32) if replay else (buffer.s[newest], buffer.a[newest], buffer.r[newest],
                                                      buffer.s2[newest], buffer.terminated[newest])
            xs, acts, rs, xs2, ends = (torch.as_tensor(v) for v in batch)
            with torch.no_grad():
                bootstrap = frozen if target_net else net
                target = rs + 0.99 * (1 - ends) * bootstrap(xs2[:, None]).max(dim=1).values
            loss = nn.functional.smooth_l1_loss(net(xs[:, None]).gather(1, acts[:, None])[:, 0], target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if t % 200 == 0:
            frozen.load_state_dict(net.state_dict())
        s = env.reset() if terminated or truncated else s2
        if t % 1000 == 0:
            curve.append(score(net))
    return curve


print("Catch, 4000 moves, 5 seeds. Return lies between -1 and 1.")
print("replay target  at 1000  2000  3000  4000 moves (median)   final: IQM [95% interval]")
for replay in (True, False):
    for target_net in (True, False):
        curves = np.array(run_seeds(lambda seed, r=replay, n=target_net: train(seed, replay=r, target_net=n), range(5)))
        low, high = bootstrap_ci(curves[:, -1], iqm)
        middle = " ".join(f"{x:5.2f}" for x in np.median(curves, axis=0))
        print(f"{replay!s:6s} {target_net!s:6s} {middle}   {iqm(curves[:, -1]):5.2f} [{low:.2f}, {high:.2f}]")
