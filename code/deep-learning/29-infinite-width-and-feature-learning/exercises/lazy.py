"""Weekend problem: the relative change of the kernel on the circle of s05 at four widths
and three scales alpha, every run stopped at the same training loss; then, at one width,
how far the weights moved and how many units changed sign at a training point."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_kernel import circle, init, net  # noqa: E402
from s10_regression import ntk2  # noqa: E402

x = circle(30)
y = torch.sin(2 * torch.linspace(0, 2 * math.pi, 31)[:-1])


def run(width, alpha, seed, target=1e-3, cap=50_000):
    p = init(width, seed=seed)
    q = {k: v.clone() for k, v in p.items()}
    for _ in range(cap):
        q = {k: v.requires_grad_() for k, v in q.items()}
        loss = 0.5 * ((alpha * (net(q, x) - net(p, x)) - y) ** 2).mean()
        if loss.item() <= target:
            break
        grads = torch.autograd.grad(loss / alpha**2, list(q.values()))
        q = {k: (v - g).detach() for (k, v), g in zip(q.items(), grads, strict=True)}
    before = ntk2(p, x, x)
    moved = sum(((q[k] - p[k]) ** 2).sum() for k in p).sqrt().item()
    now, then = x @ q["w"].T > 0, x @ p["w"].T > 0
    flips = int((now & ~then).sum()), int((then & ~now).sum())
    return ((ntk2(q, x, x) - before).norm() / before.norm()).item(), moved, flips


if __name__ == "__main__":
    print("width   relative kernel change, mean of 3 seeds: alpha 1   alpha 4   alpha 16")
    for width in (64, 256, 1_024, 4_096):
        means = [sum(run(width, a, s)[0] for s in range(3)) / 3 for a in (1.0, 4.0, 16.0)]
        print(f"{width:6,d}{means[0]:45.5f}{means[1]:10.5f}{means[2]:10.5f}")
    print("width 256, seed 0: alpha   |w - w0|   of 7,680 unit-point pairs: on   off   kernel change")
    for alpha in (1.0, 4.0, 16.0, 64.0, 256.0):
        change, moved, flips = run(256, alpha, 0)
        print(f"{alpha:24g}{moved:11.5f}{flips[0]:33d}{flips[1]:6d}{change:16.5f}")
