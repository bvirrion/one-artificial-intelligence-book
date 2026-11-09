import copy

import numpy as np
import torch
from torch import nn

N, GAMMA = 10, 0.9


def corridor(k):
    """N cells in a row. Action 0 goes left, 1 goes right, the other k - 2 stay put.
    Every move pays the cell's number over N; right from the last cell ends. Returns Q of the uniform policy."""
    to = np.zeros((N, k), int)
    for s in range(N):
        to[s] = s
        to[s, 0], to[s, 1] = max(s - 1, 0), s + 1
    r = np.repeat(np.arange(N)[:, None] / N, k, axis=1)
    ends = to == N
    to = np.minimum(to, N - 1)
    # Q = r + gamma * mean_a' Q(s', a') for non-ending moves; solve for V, then Q
    p = np.zeros((N, N))
    for s in range(N):
        for a in range(k):
            if not ends[s, a]:
                p[s, to[s, a]] += 1 / k
    v = np.linalg.solve(np.eye(N) - GAMMA * p, r.mean(axis=1))
    return to, r, ends, r + GAMMA * np.where(ends, 0.0, v[to])


class Plain(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(N, 32), nn.ReLU())
        self.q = nn.Linear(32, k)

    def forward(self, x):
        return self.q(self.body(x))


class Dueling(Plain):
    """One value per state, and one advantage per action, centred on its mean."""

    def __init__(self, k):
        super().__init__(k)
        self.v = nn.Linear(32, 1)

    def forward(self, x):
        h = self.body(x)
        a = self.q(h)
        return self.v(h) + a - a.mean(dim=1, keepdim=True)


class Uncentred(Dueling):
    """V + A with nothing to pin down how Q is split between them."""

    def forward(self, x):
        h = self.body(x)
        return self.v(h) + self.q(h)


def evaluate(head, k, seed, checks=(250, 500, 1000, 2000), keep=None):
    """TD with the expected target of the uniform policy, on (s, a) pairs drawn at random."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    to, r, ends, truth = corridor(k)
    net = head(k)
    frozen = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    eye = torch.eye(N)
    errors = []
    for t in range(1, max(checks) + 1):
        s, a = rng.integers(N, size=32), rng.integers(k, size=32)
        with torch.no_grad():
            nxt = frozen(eye[to[s, a]]).mean(dim=1)
        target = torch.as_tensor(r[s, a] + GAMMA * np.where(ends[s, a], 0.0, nxt.numpy()), dtype=torch.float32)
        loss = ((net(eye[s]).gather(1, torch.as_tensor(a)[:, None])[:, 0] - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % 100 == 0:
            frozen.load_state_dict(net.state_dict())
        if t in checks:
            with torch.no_grad():
                errors.append(float(((net(eye).numpy() - truth) ** 2).mean()))
                if keep is not None:
                    keep.append(float((net.v(net.body(eye))[:, 0].numpy() - truth.mean(axis=1)).mean()))
    return errors


print("10 actions, 5 seeds. The V head against the true V, mean over cells, at 250, 500, 1000, 2000 updates")
for head in (Dueling, Uncentred):
    for seed in range(5):
        keep = []
        errors = evaluate(head, 10, seed, keep=keep)
        print(f"{head.__name__:9s} seed {seed}: V head minus V " + " ".join(f"{x:7.3f}" for x in keep),
              f"  Q error at 2000 {errors[-1]:.3f}")
