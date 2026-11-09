"""Weekend problem: the numbers of the PPO sanity ladder, from the clipped objective to the power of the test."""
import math

import torch
from lab.rl_ppo import clipped_policy_loss

EPS, GAMMA, LAM = 0.2, 0.99, 0.95

print("Part I: the clipped objective, per sample, with clip 0.2")
for adv in (1.0, -1.0):
    values = [min(r * adv, min(max(r, 1 - EPS), 1 + EPS) * adv) for r in (0.7, 1.0, 1.3)]
    print(f"  A = {adv:+.0f}: L at r = 0.7, 1.0, 1.3: " + " ".join(f"{v:+.2f}" for v in values))
ratios = torch.tensor([0.75, 0.9, 1.0, 1.05, 1.1, 1.25, 1.3, 0.95])
_, kl, clipped = clipped_policy_loss(ratios.log(), torch.zeros(8), torch.ones(8))
print(f"  eight ratios: clip fraction {clipped:.3f}, approximate KL {kl:.4f}")

print("Part II: advantages over three steps, rewards 1, values 0.5 0.6 0.7, the last step's next value 0.8")
values = [0.5, 0.6, 0.7]
for name, end, final in (("no end", None, None), ("a fall at the second step", "fall", 0.0),
                         ("a time limit at the second step", "limit", 0.75)):
    nxt = [0.6, values[2] if end is None else final, 0.8]  # after a time limit, V of the true final state, 0.75
    deltas = [1 + GAMMA * n - v for v, n in zip(values, nxt, strict=True)]
    adv, acc = [0.0] * 3, 0.0
    for t in reversed(range(3)):
        acc = deltas[t] + (0.0 if (end and t == 1) else GAMMA * LAM * acc)  # the trace stops where an episode ends
        adv[t] = acc
    print(f"  {name:31s} deltas " + " ".join(f"{d:.4f}" for d in deltas) + "; advantages "
          + " ".join(f"{x:.4f}" for x in adv))
true = (1 - GAMMA**500) / (1 - GAMMA)
print(f"  value of 500 steps of reward 1: {true:.2f}; scaled by 1 - gamma: {true * (1 - GAMMA):.4f}")

print("Part III: reading the dashboard")


def entropy(p):
    return -p * math.log(p) - (1 - p) * math.log(1 - p)


lo, hi = 0.5, 1 - 1e-12
for _ in range(100):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if entropy(mid) > 0.292 else (lo, mid)
print(f"  entropy ln 2 = {math.log(2):.3f}; a two-action policy with entropy 0.292 picks one action with p = {lo:.3f}")
for q in (0.535, 0.55):
    kl = 0.5 * math.log(0.5 / q) + 0.5 * math.log(0.5 / (1 - q))
    print(f"  KL from p = 0.5 to q = {q}: {kl:.4f}")
print(f"  learning rate after 146 of 292 rollouts: {2.5e-4 * (1 - 146 / 292):.3g}")

print("Part IV: the power of the acceptance test")


def passes(n, m, p):
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(m, n + 1))


for p in (0.95, 0.9, 0.6, 0.5):
    print(f"  each seed passes with p = {p}: the test (8 of 10) passes with probability {passes(10, 8, p):.4f}")
n = next(n for n in range(5, 100) if passes(n, math.ceil(0.8 * n), 0.95) >= 0.95
         and passes(n, math.ceil(0.8 * n), 0.6) <= 0.05)
m = math.ceil(0.8 * n)
print(f"  fewest seeds with 80% to pass, power 95% against p = 0.6: n = {n}, m = {m}: "
      f"{passes(n, m, 0.95):.4f} and {passes(n, m, 0.6):.4f}")
