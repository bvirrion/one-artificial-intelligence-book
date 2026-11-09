"""Exercise 8: choosing which pairs to ask about, by the disagreement of three reward models, against at random."""
import numpy as np
import torch
from _load import load
from lab.rl_preferences import preference_accuracy

ns = load("s06_preferences.py")
obs, true = ns["random_segments"](4000, seed=0)
rng = np.random.default_rng(0)
pool_a, pool_b = obs[0:3000:2], obs[1:3000:2]  # 1,500 candidate pairs
pool_y = ns["rater"](true[0:3000:2], true[1:3000:2], rng)
test_a, test_b = obs[3000::2], obs[3001::2]
test_y = torch.as_tensor(ns["rater"](true[3000::2], true[3001::2], rng))
for how in ("random", "disagreement"):
    for seed in range(3):
        chosen = list(np.random.default_rng(seed).choice(1500, 50, replace=False))
        for rounds in range(4):  # fit on 50, 100, 150 and 200 pairs; choose 50 more after each but the last
            nets = [ns["RewardNet"]() for _ in range(3)]
            for k, net in enumerate(nets):
                torch.manual_seed(10 * seed + k)
                ns["fit"](net, pool_a[chosen], pool_b[chosen], pool_y[chosen], seed=10 * seed + k)
            if rounds == 3:
                break
            rest = np.setdiff1d(np.arange(1500), chosen)
            if how == "random":
                new = np.random.default_rng(seed + len(chosen)).choice(rest, 50, replace=False)
            else:
                with torch.no_grad():
                    p = np.stack([torch.sigmoid(n(pool_a[rest]).sum(1) - n(pool_b[rest]).sum(1)).numpy() for n in nets])
                new = rest[np.argsort(-p.var(0))[:50]]
            chosen += list(new)
        with torch.no_grad():
            acc = np.mean([preference_accuracy(n(test_a).sum(1), n(test_b).sum(1), test_y) for n in nets])
        print(f"{how:12s} seed {seed}: trained on {len(chosen)} pairs, {len(chosen) - 50} of them chosen; "
              f"the three models' held-out accuracy {acc:.1%}")
