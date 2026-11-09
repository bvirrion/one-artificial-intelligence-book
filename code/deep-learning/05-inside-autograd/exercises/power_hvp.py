"""The largest eigenvalue of a Hessian, from products only, against the dense one."""
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.func import functional_call, hessian

digits = load_digits()
X = torch.tensor(digits.data[:256] / 16.0, dtype=torch.float64)
Y = torch.tensor(digits.target[:256])
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 6), nn.Tanh(), nn.Linear(6, 10)).double()
params = list(net.parameters())
n = sum(p.numel() for p in params)


def hvp(v):
    grads = torch.autograd.grad(nn.functional.cross_entropy(net(X), Y), params, create_graph=True)
    flat = torch.cat([g.reshape(-1) for g in grads])
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(flat @ v, params)])


v = torch.randn(n, dtype=torch.float64)
for i in range(61):
    w = hvp(v)
    value = (v @ w / (v @ v)).item()
    v = w / w.norm()
    if i in (1, 5, 20, 60):
        print(f"product {i + 1:2d}: estimate {value:.5f}")


def flat_loss(theta):
    named, start = {}, 0
    for name, p in net.named_parameters():
        named[name] = theta[start:start + p.numel()].reshape(p.shape)
        start += p.numel()
    return nn.functional.cross_entropy(functional_call(net, named, (X,)), Y)


theta = torch.cat([p.detach().reshape(-1) for p in params])
H = hessian(flat_loss)(theta)
print(f"parameters {n}, dense Hessian {H.shape[0]}x{H.shape[1]}", end=", ")
print(f"largest eigenvalue {torch.linalg.eigvalsh(H)[-1].item():.5f}")
