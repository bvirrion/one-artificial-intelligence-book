import torch
from s01_path import f, mlp, train
from s03_spectrum import hessian


def hvp_at(model, theta):
    """v -> Hv at theta: one backward pass through the gradient, no Hessian stored."""
    theta = theta.clone().requires_grad_()
    g = torch.autograd.grad(f(model, theta), theta, create_graph=True)[0]
    return lambda v: torch.autograd.grad(g, theta, v, retain_graph=True)[0]


def power(hvp, n, iters=100, seed=0):
    """Power iteration, v <- Hv / |Hv|: the eigenvalue of largest magnitude, and v."""
    v = torch.randn(n, generator=torch.Generator().manual_seed(seed))
    for _ in range(iters):
        w = hvp(v)
        v = w / w.norm()
    return (v @ hvp(v)).item(), v


if __name__ == "__main__":
    known = torch.diag(torch.tensor([5.0, 3.0, 1.0, 0.5]))
    print(f"eigenvalues 5, 3, 1 and 0.5: power iteration {power(known.mv, 4)[0]:.4f}")
    model = mlp()
    end = train(model)
    hvp = hvp_at(model, end)
    exact = torch.linalg.eigvalsh(hessian(model, end))[-1].item()
    for iters in (5, 20, 100):
        print(f"network, {iters:3d} products: {power(hvp, len(end), iters)[0]:.6f}"
              f"   (dense Hessian {exact:.6f})")
