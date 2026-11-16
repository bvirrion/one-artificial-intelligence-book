"""The problem: a portfolio of 40 simulated model changes, each with random changes to
accuracy, tone, giving up and coming back; each is tested on thumbs up (the proxy) and
on problems solved per user (the goal)."""
import numpy as np
from kit import OLD, expsim, product

rng = np.random.default_rng(7)
rows = []
for k in range(40):
    shift = rng.uniform(-0.08, 0.04)
    new = np.clip(OLD + shift, 0, 1)
    kw = dict(tone=rng.uniform(0, 0.15), calm=rng.uniform(-0.15, 0.25),
              like=rng.uniform(-0.04, 0.08))
    arm = expsim.assign(np.arange(product.USERS), f"change-{k}")
    conv, people = product.simulate(OLD, new, arm=arm, seed=100 + k, **kw)
    who = np.flatnonzero(people["eligible"])
    t = product.ratio(*(product.per_user(conv, c, range(8, 12))[who]
                        for c in ("ups", "rated")), arm[who])
    g = expsim.difference(product.per_user(conv, "solved", range(8, 12))[who], arm[who])
    rows.append((t.estimate, t.low, g.estimate, g.low, g.high))
t, t_low, g, g_low, g_high = np.array(rows).T
rho = np.corrcoef(t, g)[0, 1]
won = t_low > 0
print(f"40 changes: correlation of the proxy's and the goal's effects {rho:+.2f}")
print(f"proxy significantly up: {won.sum()}; of those, goal effect below zero "
      f"{np.sum(g[won] < 0)}, significantly below zero {np.sum(g_high[won] < 0)}")
print(f"arccos(rho) / pi = {np.arccos(rho) / np.pi:.2f}")
print(f"shipping on the goal instead: {np.sum(g_low > 0)} significant wins")
