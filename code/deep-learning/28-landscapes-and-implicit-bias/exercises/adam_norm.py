"""Exercise 6: s11's underdetermined least squares by gradient descent with momentum and
by Adam, both from zero: which reach the minimum-norm solution?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s11_min_norm import a, b  # noqa: E402

if __name__ == "__main__":
    best = torch.linalg.pinv(a) @ b
    print(f"minimum norm {best.norm():.4f}")
    for name, make in (("momentum 0.9", lambda w: torch.optim.SGD([w], lr=0.002, momentum=0.9)),
                       ("Adam", lambda w: torch.optim.Adam([w], lr=0.01))):
        w = torch.zeros(100, requires_grad=True)
        opt = make(w)
        for _ in range(20_000):
            opt.zero_grad()
            (0.5 * (a @ w - b).square().sum()).backward()
            opt.step()
        w = w.detach()
        print(f"{name:13s}: residual {(a @ w - b).norm():.1e}, norm {w.norm():.4f}, "
              f"|w - pinv b| {(w - best).norm():.4f}")
