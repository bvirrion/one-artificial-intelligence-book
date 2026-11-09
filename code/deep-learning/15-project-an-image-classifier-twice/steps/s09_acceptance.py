import numpy as np
import torch
from lab import micro
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F


class Adam:
    """Adam as the PyTorch documentation writes it, for micro's parameters."""

    def __init__(self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.parameters, self.lr, self.betas, self.eps = list(parameters), lr, betas, eps
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]
        self.t = 0

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.parameters, self.m, self.v, strict=True):
            m[:] = b1 * m + (1 - b1) * p.grad
            v[:] = b2 * v + (1 - b2) * p.grad**2
            p.data -= self.lr * self.direction(m, v)

    def direction(self, m, v):
        """The bias-corrected moments, and eps outside the root."""
        b1, b2 = self.betas
        m_hat, v_hat = m / (1 - b1**self.t), v / (1 - b2**self.t)
        return m_hat / (np.sqrt(v_hat) + self.eps)


def kaiming_(layer, rng):
    """He initialisation for a layer that feeds a ReLU: weights N(0, 2/fan_in), bias 0."""
    fan_in = layer.weight.shape[1]
    layer.weight.data = rng.normal(0.0, np.sqrt(2.0 / fan_in), layer.weight.shape)
    layer.bias.data = np.zeros(layer.bias.shape)


train_x, train_y, test_x, test_y = load_fashion()
x32, y32, tx32 = train_x[:10_000].flatten(1), train_y[:10_000], test_x.flatten(1)
x64, y, tx64, ty = x32.double().numpy(), y32.numpy(), tx32.double().numpy(), test_y.numpy()
EPOCHS = 3


def plan(seed):
    """The batches of every epoch, as arrays of indices into the 10,000 images."""
    rng = np.random.default_rng(seed)
    return [b for _ in range(EPOCHS) for b in np.array_split(rng.permutation(10_000), 156)]


def torch_plan():
    """PyTorch's own shuffling, into batches of the same sizes."""
    return [b for _ in range(EPOCHS) for b in torch.randperm(10_000).tensor_split(156)]


def start(seed):
    """PyTorch's initial weights for this seed, as NumPy arrays under the same names."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    return {name: value.double().numpy() for name, value in model.state_dict().items()}


def micro_run(seed, make=Adam):
    """784-256-10 in micro, PyTorch's init, Adam at 0.001 -> loss by step, test accuracy."""
    micro.manual_seed(seed)
    model = micro.Sequential(micro.Linear(784, 256), micro.ReLU(), micro.Linear(256, 10))
    model.load_state_dict(start(seed))
    opt, losses = make(model.parameters()), []
    for batch in plan(seed):
        loss = micro.cross_entropy(model(micro.Tensor(x64[batch])), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
    return np.array(losses), (model(micro.Tensor(tx64)).data.argmax(1) == ty).mean()


def torch_run(seed):
    """784-256-10 in PyTorch, with its defaults -> loss at every step, test accuracy."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).double()
    xs, test = torch.from_numpy(x64), torch.from_numpy(tx64)
    opt, losses = torch.optim.Adam(model.parameters(), lr=1e-3), []
    for batch in map(torch.from_numpy, plan(seed)):
        loss = F.cross_entropy(model(xs[batch]), y32[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        return np.array(losses), (model(test).argmax(1) == test_y).double().mean().item()


class Rearranged(Adam):
    """The same rule, in the order PyTorch's own loop computes it: not a mutant."""

    def direction(self, m, v):
        b1, b2 = self.betas
        return m / (1 - b1**self.t) / (np.sqrt(v) / np.sqrt(1 - b2**self.t) + self.eps)


class EpsInside(Adam):
    def direction(self, m, v):
        b1, b2 = self.betas
        return m / (1 - b1**self.t) / np.sqrt(v / (1 - b2**self.t) + self.eps)


class NoBiasCorrection(Adam):
    def direction(self, m, v):
        return m / (np.sqrt(v) + self.eps)


RULES = {"as written": Adam, "rearranged": Rearranged, "eps inside the root": EpsInside,
         "no bias correction": NoBiasCorrection, "eps 1e-6": lambda p: Adam(p, eps=1e-6),
         "beta2 0.99": lambda p: Adam(p, betas=(0.9, 0.99))}
reference = torch_run(0)[0]
for name, make in RULES.items():
    gap = np.abs(micro_run(0, make)[0] / reference - 1).max()
    verdict = "pass" if gap < 1e-12 else "FAIL"
    print(f"{name:20s} largest relative gap in the loss {gap:.1e}   {verdict}")
