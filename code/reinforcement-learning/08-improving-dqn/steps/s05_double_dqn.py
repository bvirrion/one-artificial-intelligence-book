import copy

import numpy as np
import torch
from lab.rl_replay import ReplayBuffer
from lab.rl_stats import bootstrap_ci, iqm
from torch import nn

ARMS, EPISODES = 10, 300
A, B = np.array([1.0, 0.0], np.float32), np.array([0.0, 1.0], np.float32)
VALID = {0: 2, 1: ARMS}  # state A has left (0) and right (1); state B has ARMS arms


def values(net, xs):
    """Q for a batch of states, with the actions a state doesn't have set to minus infinity."""
    q = net(xs)
    allowed = torch.arange(ARMS)[None, :] < torch.where(xs[:, 0:1] > 0, 2, ARMS)
    return q.masked_fill(~allowed, -torch.inf)


def bootstrap(net, frozen, xs2):
    with torch.no_grad():
        return values(frozen, xs2).max(dim=1).values


def double(net, frozen, xs2):
    """The online network chooses the action; the frozen copy says what it is worth."""
    with torch.no_grad():
        choice = values(net, xs2).argmax(dim=1)
        return values(frozen, xs2).gather(1, choice[:, None])[:, 0]


def run(seed, target_fn=bootstrap, period=50):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, ARMS))
    frozen = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    buffer = ReplayBuffer(1000, (2,), (), seed)
    lefts, updates = [], 0
    for _ in range(EPISODES):
        s, over = A, False
        while not over:
            with torch.no_grad():
                q = values(net, torch.as_tensor(s)[None])[0]
            n = VALID[int(s[1])]
            a = int(rng.integers(n)) if rng.random() < 0.1 else int(q.argmax())
            if s is A:
                lefts.append(a == 0)
                s2, r, over = (B, 0.0, False) if a == 0 else (A, 0.0, True)
            else:
                s2, r, over = A, float(rng.normal(-0.1, 1.0)), True
            buffer.add(s, a, r, s2, over)
            xs, acts, rs, xs2, ends = (torch.as_tensor(v) for v in buffer.sample(32))
            target = rs + (1 - ends) * target_fn(net, frozen, xs2)
            loss = ((net(xs).gather(1, acts[:, None])[:, 0] - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            updates += 1
            if updates % period == 0:
                frozen.load_state_dict(net.state_dict())
            s = s2
    with torch.no_grad():
        q_left = float(net(torch.as_tensor(A)[None])[0, 0])
    return np.mean(lefts[-100:]), q_left


def report(name, target_fn, period=50):
    rows = np.array([run(seed, target_fn, period) for seed in range(20)])
    low, high = bootstrap_ci(rows[:, 0], iqm)
    print(f"{name:11s} left taken: IQM {iqm(rows[:, 0]):.1%} [{low:.1%}, {high:.1%}],"
          f" range {rows[:, 0].min():.0%} to {rows[:, 0].max():.0%}; Q(A, left): median {np.median(rows[:, 1]):.3f}")


print("20 seeds, 300 episodes, a network in place of the table, replay, a copy refreshed every 50 updates")
print("share of the last 100 episodes that take left")
report("DQN", bootstrap)
report("Double DQN", double)
print("true value of left -0.1, of right 0; exploring alone takes left 5% of the time")
