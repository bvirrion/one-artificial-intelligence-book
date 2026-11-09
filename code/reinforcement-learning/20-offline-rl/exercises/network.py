"""Exercise 8: fitted Q-iteration with a small network on the grid's coordinates instead of a table, on s01's log
(right and down only): Q - true Q on the pairs the log tried and on those it never tried, and the greedy return.
5 seeds."""
import numpy as np
import torch
from _load import load
from torch import nn

ns = load("s08_deep_cql.py")
env = ns["grid"]()
log, _ = ns["collect"](env, ns["logger"](0.0), 200, 0)
s, a, r, s2, done, counts = ns["arrays"](log, env.n_states)
best = ns["exact_q"](env)
cells = torch.tensor([divmod(c, 5) for c in range(env.n_states)], dtype=torch.float32) / 4
free = np.array([c not in env.walls and c not in env.rewards for c in range(env.n_states)])
seen, unseen = (counts > 0) & free[:, None], (counts == 0) & free[:, None] & (counts.sum(1, keepdims=True) > 0)
x, x2 = cells[s], cells[s2]
a_, r_, d_ = torch.tensor(a), torch.tensor(r, dtype=torch.float32), torch.tensor(done, dtype=torch.float32)
for seed in range(5):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(60):  # 60 rounds of fitted Q-iteration, each a regression of 200 full-batch steps
        with torch.no_grad():
            y = r_ + ns["GAMMA"] * (1 - d_) * net(x2).max(1).values
        for _ in range(200):
            loss = ((net(x).gather(1, a_[:, None]).squeeze(1) - y) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        q = net(cells).numpy()
    print(f"seed {seed}: loss {loss.item():.4f}; Q - true Q on tried pairs {np.mean(q[seen] - best[seen]):+.2f}, on "
          f"untried {np.mean(q[unseen] - best[unseen]):+.2f} (largest {np.max(q[unseen] - best[unseen]):+.2f}); "
          f"greedy return {ns['play'](env, q):.0f}")
