"""Exercise 5: the CartPole log of s07 with k episodes of a random policy added, which fall within a few dozen steps:
offline DQN, 3 seeds, for k = 0, 10 and 100."""
import numpy as np
import torch
from _load import load

ns = load("s08_deep_cql.py")
good = ns["cartpole_log"]()
for k in (0, 10, 100):
    env, rng, extra = ns["CartPole"](), np.random.default_rng(7), []
    for e in range(k):
        s, done = env.reset(seed=50_000 + e), False
        while not done:
            a = int(rng.integers(2))
            s2, r, terminated, truncated, _ = env.step(a)
            extra.append((s, a, r, s2, terminated))
            s, done = s2, terminated or truncated
    log = good if not extra else [torch.cat([g, torch.tensor(np.array(x), dtype=torch.float32)])
                                  for g, x in zip(good, zip(*extra, strict=True), strict=True)]
    results = []
    for seed in range(3):
        q = ns["offline_dqn"](log, seed)[0]
        with torch.no_grad():
            results.append((q(good[0]).mean().item(), ns["balance"](q)))
    print(f"{k:3d} random episodes: {len(log[1]):,} transitions, {int(log[4].sum())} terminal; mean Q on the good "
          f"log {', '.join(f'{m:.1f}' for m, _ in results)}; return {', '.join(f'{r:.1f}' for _, r in results)}")
