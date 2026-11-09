"""Heavy ball on f(x) = x^2 / 2: the largest learning rate that still converges, for three momentums."""
import torch


def converges(lr, beta, steps=2000):
    x, velocity = torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
    for _ in range(steps):
        velocity = beta * velocity - lr * x
        x = x + velocity
    return abs(x.item()) < 1.0


for beta in (0.0, 0.5, 0.9):
    low, high = 0.0, 10.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if converges(middle, beta) else (low, middle)
    print(f"beta {beta}: largest stable lr {low:.3f}   2 * (1 + beta) = {2 * (1 + beta):.3f}")
