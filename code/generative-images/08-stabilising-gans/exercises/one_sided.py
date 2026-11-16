"""Exercise 7: the two-sided gradient penalty of s05 against a one-sided one, max(0, |grad| - 1)^2,
and a weight of 1 against 10: the critic's estimate of W1 between the ring and the turned ring."""
import _path  # noqa: F401
import torch
from s03_critic import report, train_critic, w1_exact


def penalty(weight, one_sided):
    def pen(f, x, y, g):
        a = torch.rand(len(x), 1, generator=g)
        mid = (a * x + (1 - a) * y).requires_grad_(True)
        norm = torch.autograd.grad(f(mid).sum(), mid, create_graph=True)[0].norm(dim=1)
        gap = (norm - 1).clamp(min=0) if one_sided else norm - 1
        return weight * (gap ** 2).mean()
    return pen


print(f"W1 by matching {w1_exact():.3f}")
for weight in (1.0, 10.0):
    for one_sided in (False, True):
        gap, mean, top, _ = report(train_critic(penalty=penalty(weight, one_sided)))
        kind = "one-sided" if one_sided else "two-sided"
        print(f"weight {weight:4.1f}, {kind}: estimate {gap:.3f}; |grad f| mean {mean:.3f},"
              f" max {top:.3f}")
