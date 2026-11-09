"""Weekend problem: the beta rule on a two-reply world, in closed form and by search; and a member of the family
derived from the reverse KL, KL(ref || pi), checked on the four-reply table of the chapter."""
import math

import torch

# Part A: two replies, reference (p, 1 - p), reward gap delta.
p, delta = 0.3, 1.0


def kl_closed(beta: float) -> float:
    q = 1 / (1 + math.exp(-(delta / beta + math.log(p / (1 - p)))))
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def search(objective, ref, steps: int = 8000) -> torch.Tensor:
    logits = ref.log().clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.02)
    for _ in range(steps):
        loss = -objective(logits.softmax(0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return logits.softmax(0).detach()


ref2, r2 = torch.tensor([p, 1 - p]), torch.tensor([delta, 0.0])
print("beta   KL closed form   KL by search   pi(better reply)")
for beta in (0.1, 0.3, 1.0, 3.0, 10.0):
    pi = search(lambda q, b=beta: (q * r2).sum() - b * (q * (q / ref2).log()).sum(), ref2)
    print(f"{beta:<5}  {kl_closed(beta):14.4f}  {(pi * (pi / ref2).log()).sum().item():12.4f}  {pi[0].item():16.4f}")

# Part B: the reverse KL. Setting the derivative of E_pi[r] - beta KL(ref || pi) to zero gives
# pi(y) = beta ref(y) / (mu - r(y)), with mu > max r chosen so that pi sums to 1.
ref4, r4, beta = torch.tensor([0.40, 0.20, 0.30, 0.10]), torch.tensor([1.0, 1.5, 0.0, 0.5]), 0.5
lo, hi = r4.max().item() + 1e-9, r4.max().item() + 10.0
for _ in range(200):
    mu = (lo + hi) / 2
    lo, hi = (mu, hi) if (beta * ref4 / (mu - r4)).sum() > 1 else (lo, mu)
closed = beta * ref4 / (mu - r4)
found = search(lambda q: (q * r4).sum() - beta * (ref4 * (ref4 / q).log()).sum(), ref4)
print("reverse KL, four replies: closed form", " ".join(f"{x:.4f}" for x in closed.tolist()),
      "| search", " ".join(f"{x:.4f}" for x in found.tolist()))
gap = beta * (ref4[0] / closed[0] - ref4[1] / closed[1])  # r(Sure! 7) - r(7) from the policy alone
print(f"reward gap Sure! 7 - 7 from beta (ref/pi): {gap.item():.4f} (true {(r4[1] - r4[0]).item():.4f})")
