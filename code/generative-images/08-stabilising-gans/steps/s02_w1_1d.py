import math

import torch


def w1_sorted(x, y):
    """W1 between two equal-size samples on the line: match them in sorted order."""
    return (x.sort().values - y.sort().values).abs().mean().item()


def dual(f, x, y):
    """E_q f - E_p f for a 1-Lipschitz f: a lower bound on W1(p, q)."""
    return (f(y).mean() - f(x).mean()).item()


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200000, generator=g)  # p = N(0, 1)
    y = 2 * torch.randn(200000, generator=g)  # q = N(0, 2^2)
    cases = {"shift, q = N(2, 1)": (x + 2, 2.0, lambda t: t),
             "scale, q = N(0, 4)": (y, math.sqrt(2 / math.pi), torch.abs)}
    others = {"tanh": torch.tanh, "x / 2": lambda t: t / 2, "|x| - 1 clipped": lambda t:
              (t.abs() - 1).clamp(min=0)}
    for name, (y, exact, best) in cases.items():
        print(f"{name}: sorted {w1_sorted(x, y):.4f}, exact {exact:.4f},"
              f" best f {dual(best, x, y):.4f}")
        print("   other 1-Lipschitz f: "
              + ", ".join(f"{k} {dual(f, x, y):.4f}" for k, f in others.items()))
