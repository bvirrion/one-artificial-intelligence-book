import math

import torch

torch.set_default_dtype(torch.float64)


def init(width, d=2, seed=0):
    """A two-layer ReLU network in the NTK parameterisation: every weight starts N(0, 1)."""
    g = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(width, d, generator=g), "a": torch.randn(width, generator=g)}


def net(p, x):
    """f(x) = a . relu(W x / sqrt(d)) / sqrt(n): the scale sits in the formula."""
    n, d = p["w"].shape
    return torch.relu(x @ p["w"].T / math.sqrt(d)) @ p["a"] / math.sqrt(n)


def circle(k):
    """k points on the circle of radius sqrt(2), so |x|^2 = d: a 1-D input, the angle."""
    t = torch.linspace(0, 2 * math.pi, k + 1)[:-1]
    return torch.stack([t.cos(), t.sin()], 1) * math.sqrt(2)


def kernel_by_hand(p, x):
    """Theta(x_i, x_j): the dot product of the parameter gradients of f at x_i and at x_j."""
    grads = []
    for point in x:
        q = {k: v.clone().requires_grad_() for k, v in p.items()}
        g = torch.autograd.grad(net(q, point[None])[0], list(q.values()))
        grads.append(torch.cat([t.flatten() for t in g]))
    grads = torch.stack(grads)
    return grads @ grads.T


if __name__ == "__main__":
    p, x = init(width=100), circle(5)
    theta = kernel_by_hand(p, x)
    print(f"{sum(v.numel() for v in p.values())} parameters, 5 points on a circle")
    print(theta.numpy().round(3))
    print(f"symmetric: {torch.equal(theta, theta.T)}, smallest eigenvalue "
          f"{torch.linalg.eigvalsh(theta)[0]:.4f}")
