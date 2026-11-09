import torch
from s01_path import accuracy, f, mlp, train

TS = torch.linspace(0, 1, 21).tolist()


def bezier(a, middle, b, t):
    """The quadratic curve from a to b pulled towards middle (Garipov et al.)."""
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * middle + t ** 2 * b


def bend(model, a, b, lr=0.1, steps=1_000):
    """Train the middle point so that the mean loss at 9 points of the curve is low."""
    middle = (a + b) / 2
    inside = torch.linspace(0.1, 0.9, 9).tolist()
    mean = lambda m: sum(f(model, bezier(a, m, b, t)) for t in inside) / 9  # noqa: E731
    for _ in range(steps):
        middle = middle - lr * torch.func.grad(mean)(middle)
    return middle


if __name__ == "__main__":
    model = mlp()
    a, b = train(model), train(mlp(seed=1))
    print(f"two minima: training loss {f(model, a):.4f} and {f(model, b):.4f}, "
          f"distance {(a - b).norm():.1f}")
    middle = bend(model, a, b)
    for name, path in (("line", [(1 - t) * a + t * b for t in TS]),
                       ("curve", [bezier(a, middle, b, t) for t in TS])):
        worst = max(f(model, p).item() for p in path)
        low = min(accuracy(model, p) for p in path)
        print(f"{name:5s}: highest training loss {worst:.4f}, lowest test accuracy "
              f"{low:.3f}")
