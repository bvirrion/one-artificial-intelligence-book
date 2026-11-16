import torch
from s02_explicit import errors, train


def implicit(net, x, g):
    """Hyvarinen's objective: tr(grad_x s) + |s|^2 / 2 at the data; the true score never
    appears. The trace takes one backward pass per dimension."""
    x = x.requires_grad_(True)
    s = net(x)
    trace = sum(torch.autograd.grad(s[:, i].sum(), x, create_graph=True)[0][:, i]
                for i in range(x.shape[1]))
    return (trace + 0.5 * (s ** 2).sum(1)).mean()


if __name__ == "__main__":
    e = errors(train(implicit))
    print("median relative error by distance to the nearest centre:"
          f" < 0.3: {e[0]:.3f}; 0.3 to 1: {e[1]:.3f}; > 1: {e[2]:.3f}")
