import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


def reward(s2, g):
    """-1 until every bit matches the goal, 0 on arrival."""
    return 0.0 if (s2 == g).all() else -1.0


class Replay:
    def __init__(self, n, size=200_000):
        self.x, self.x2 = np.zeros((size, 2 * n), np.float32), np.zeros((size, 2 * n), np.float32)
        self.a, self.r, self.size, self.count = np.zeros(size, np.int64), np.zeros(size, np.float32), size, 0

    def add(self, s, a, s2, g, r):
        i = self.count % self.size
        self.x[i], self.x2[i], self.a[i], self.r[i] = np.r_[s, g], np.r_[s2, g], a, r
        self.count += 1

    def sample(self, batch, rng):
        i = rng.integers(min(self.count, self.size), size=batch)
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.a[i]), torch.from_numpy(self.r[i]), \
            torch.from_numpy(self.x2[i])


def episode(net, n, rng, eps):
    """At most n flips from a random state toward a random other goal; returns the states, actions and goal."""
    s, g = rng.integers(0, 2, n), rng.integers(0, 2, n)
    while (s == g).all():
        g = rng.integers(0, 2, n)
    states, actions = [s], []
    for _ in range(n):
        with torch.no_grad():
            greedy = int(net(torch.tensor(np.r_[s, g], dtype=torch.float32)).argmax())
        a = int(rng.integers(n)) if rng.random() < eps else greedy
        s = s.copy()
        s[a] ^= 1
        states.append(s)
        actions.append(a)
        if (s == g).all():
            break
    return states, actions, g


def store(replay, states, actions, g, rng):
    """Each transition once, with the goal of its episode."""
    for t, a in enumerate(actions):
        replay.add(states[t], a, states[t + 1], g, reward(states[t + 1], g))


def train(n, store=store, episodes=2000, seed=0, batch=128, gamma=0.98, eps=0.2):
    """DQN with the goal as an input: Q(s, g) gives one value per bit to flip; one update per episode. Returns the
    net, with the number of rewarded transitions its replay held."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Linear(2 * n, 256), nn.ReLU(), nn.Linear(256, n))
    target = nn.Sequential(nn.Linear(2 * n, 256), nn.ReLU(), nn.Linear(256, n))
    target.load_state_dict(net.state_dict())
    opt, replay = torch.optim.Adam(net.parameters(), lr=1e-3), Replay(n)
    for ep in range(episodes):
        store(replay, *episode(net, n, rng, eps), rng)
        x, a, r, x2 = replay.sample(batch, rng)
        with torch.no_grad():
            y = r + gamma * (r < 0) * target(x2).max(1).values  # no bootstrap past the goal
        loss = ((net(x).gather(1, a[:, None]).squeeze(1) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 50 == 49:
            target.load_state_dict(net.state_dict())
    net.rewards_seen = int((replay.r[: min(replay.count, replay.size)] == 0).sum())
    return net


def success(net, n, pairs=1000, seed=123):
    """The share of fresh (start, goal) pairs the greedy policy reaches within n flips."""
    rng = np.random.default_rng(seed)
    s, g = rng.integers(0, 2, (pairs, n)), rng.integers(0, 2, (pairs, n))
    done = (s == g).all(1)
    for _ in range(n):
        with torch.no_grad():
            a = net(torch.tensor(np.c_[s, g], dtype=torch.float32)).argmax(1).numpy()
        s[np.arange(pairs), a] ^= 1
        done |= (s == g).all(1)
    return done.mean()


def hit_probability(n):
    """Exact chance that n random flips from a random start reach a random other goal: the distance to the goal is a
    chain that falls with probability d / n and rises otherwise."""
    from math import comb
    p = np.array([comb(n, d) for d in range(n + 1)], float) / (2**n - 1)
    p[0], hit = 0.0, 0.0
    for _ in range(n):
        q = np.zeros(n + 1)
        q[:-1] += p[1:] * np.arange(1, n + 1) / n  # one bit closer
        q[1:] += p[:-1] * (n - np.arange(n)) / n  # one bit further
        hit += q[0]
        p, p[0] = q, 0.0  # an episode that arrives stops there
    return hit


rng = np.random.default_rng(0)
s, g = rng.integers(0, 2, (200_000, 8)), rng.integers(0, 2, (200_000, 8))
keep = ~(s == g).all(1)
s, g, hit = s[keep], g[keep], np.zeros(keep.sum(), bool)
for _ in range(8):
    s[np.arange(len(s)), rng.integers(8, size=len(s))] ^= 1
    hit |= (s == g).all(1)
print(f"8 bits, random flips: {hit.mean():.4f} of {len(s):,} episodes reach the goal; exact {hit_probability(8):.4f}")
for n in (5, 8, 10, 15, 20, 40):
    p = hit_probability(n)
    print(f"{n:2d} bits: chance {p:.2e}, {p * 2**n:.2f} x 2^-n; "
          f"expected rewards in 2,000 random episodes {2000 * p:.3g}")
