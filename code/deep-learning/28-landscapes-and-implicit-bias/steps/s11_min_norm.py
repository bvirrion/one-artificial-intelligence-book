import torch

torch.set_default_dtype(torch.float64)
g = torch.Generator().manual_seed(0)
a, b = torch.randn(20, 100, generator=g), torch.randn(20, generator=g)  # 100 unknowns


def descend(w, steps=5_000):
    """Gradient descent on |aw - b|^2 / 2 with step 1 / s_max^2."""
    lr = 1 / torch.linalg.matrix_norm(a, 2) ** 2
    for _ in range(steps):
        w = w - lr * a.T @ (a @ w - b)
    return w


if __name__ == "__main__":
    pinv = torch.linalg.pinv(a)
    best = pinv @ b  # the solution of smallest norm
    print(f"pseudo-inverse: residual {(a @ best - b).norm():.1e}, norm {best.norm():.4f}")
    starts = {"zero": torch.zeros(100), "random": torch.randn(100, generator=g)}
    for name, start in starts.items():
        w = descend(start)
        hidden = start - pinv @ (a @ start)  # the part of the start that a cannot see
        print(f"start {name:6s}: residual {(a @ w - b).norm():.1e}, norm {w.norm():.4f}, "
              f"|w - pinv b| {(w - best).norm():.4f}, |w - pinv b - hidden| "
              f"{(w - best - hidden).norm():.1e}")
