import torch
from s01_path import f, mlp, train
from s02_slice import direction


def hessian(model, theta):
    """The full Hessian of f at theta, one row per backward pass through the gradient."""
    theta = theta.clone().requires_grad_()
    g = torch.autograd.grad(f(model, theta), theta, create_graph=True)[0]
    rows = [torch.autograd.grad(g, theta, e, retain_graph=True)[0]
            for e in torch.eye(len(g))]
    return torch.stack(rows)


if __name__ == "__main__":
    model = mlp()
    end = train(model)
    h = hessian(model, end)
    values = torch.linalg.eigvalsh(h)
    print(f"Hessian {tuple(h.shape)}: largest eigenvalue {values[-1]:.3f}, smallest "
          f"{values[0]:.4f}, mean {values.mean():.4f}")
    print(f"eigenvalues below -1e-6: {int((values < -1e-6).sum())}, "
          f"above 1e-6: {int((values > 1e-6).sum())}")
    for seed in (1, 2):
        d = direction(model, end, seed)
        print(f"curvature along d{seed}: d'Hd / |d|^2 = {d @ h @ d / (d @ d):.4f}")
