import torch

PATHS = 20000


def brownian(n, g, paths=PATHS, t=1.0):
    """W at the n + 1 times k t / n: W(0) = 0, then sums of independent N(0, t / n) steps."""
    dw = torch.randn(paths, n, generator=g, dtype=torch.float64) * (t / n) ** 0.5
    return torch.cat([torch.zeros(paths, 1, dtype=torch.float64), dw.cumsum(1)], 1)


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    for n in (8, 128, 1024):
        w = brownian(n, g)
        var = " ".join(f"{float(w[:, n * j // 4].var()):.3f}" for j in (1, 2, 4))
        first, second = w[:, n // 2] - w[:, 0], w[:, n] - w[:, n // 2]
        corr = float(torch.corrcoef(torch.stack([first, second]))[0, 1])
        steps = w.diff(dim=1)
        print(f"n {n:4d}: variance at t = 0.25, 0.5, 1: {var}; halves' correlation"
              f" {corr:+.3f}")
        print(f"        sum of |steps| {float(steps.abs().sum(1).mean()):6.2f},"
              f" sum of squared steps {float((steps ** 2).sum(1).mean()):.3f}"
              f" (sd {float((steps ** 2).sum(1).std()):.3f})")
