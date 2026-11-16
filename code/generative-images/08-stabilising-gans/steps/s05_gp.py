import torch
from s03_critic import report, train_critic, w1_exact
from s04_clip_range import separation


def gradient_penalty(f, x, y, g, weight=10.0, create_graph=True):
    """weight * (|grad f| - 1)^2 at random points on the lines between real and generated."""
    a = torch.rand(len(x), 1, generator=g)
    mid = (a * x + (1 - a) * y).requires_grad_(True)
    grad = torch.autograd.grad(f(mid).sum(), mid, create_graph=create_graph)[0]
    return weight * ((grad.norm(dim=1) - 1) ** 2).mean()


def penalty_without_graph(f, x, y, g):
    return gradient_penalty(f, x, y, g, create_graph=False)


if __name__ == "__main__":
    print(f"W1 by matching: {w1_exact():.3f}")
    for name, pen in (("penalty", gradient_penalty),
                      ("no create_graph", penalty_without_graph)):
        f = train_critic(penalty=pen)
        gap, mean, top, _ = report(f)
        print(f"{name:15s}: E_p f - E_q f {gap:8.3f}; |grad f| on the lines mean {mean:7.3f},"
              f" max {top:8.3f}; P(f(x) > f(y)) {separation(f):.3f}")
