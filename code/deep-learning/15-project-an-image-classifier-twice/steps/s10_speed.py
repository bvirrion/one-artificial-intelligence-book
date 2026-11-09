import time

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


def micro_run(seed):
    """784-256-10 in micro, PyTorch's init, Adam at 0.001 -> loss by step, test accuracy."""
    micro.manual_seed(seed)
    model = micro.Sequential(micro.Linear(784, 256), micro.ReLU(), micro.Linear(256, 10))
    model.load_state_dict(start(seed))
    opt, losses = Adam(model.parameters()), []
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


def clocked(step, batches):
    """Run step(batch) -> (inputs, loss, optimiser), timing each part -> ms per step."""
    clock = dict.fromkeys(("forward and loss", "backward", "optimiser"), 0.0)
    for batch in batches:
        t0 = time.perf_counter()
        loss, opt = step(batch)
        t1 = time.perf_counter()
        opt.zero_grad()
        loss.backward()
        t2 = time.perf_counter()
        opt.step()
        t3 = time.perf_counter()
        for part, seconds in zip(clock, (t1 - t0, t2 - t1, t3 - t2), strict=True):
            clock[part] += 1000 * seconds / len(batches)
    return clock


micro_model = micro.Sequential(micro.Linear(784, 256), micro.ReLU(), micro.Linear(256, 10))
micro_model.load_state_dict(start(0))
micro_opt = Adam(micro_model.parameters())
torch_model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).double()
torch_opt, x64_t = torch.optim.Adam(torch_model.parameters(), lr=1e-3), torch.from_numpy(x64)
batches = plan(0)[:156]
ours = clocked(lambda b: (micro.cross_entropy(micro_model(micro.Tensor(x64[b])), y[b]),
                          micro_opt), batches)
theirs = clocked(lambda b: (F.cross_entropy(torch_model(x64_t[b]), y32[b]), torch_opt),
                 [torch.from_numpy(b) for b in batches])
for part in ours:
    print(f"{part:16s} micro {ours[part]:6.3f} ms   torch {theirs[part]:6.3f} ms"
          f"   ratio {ours[part] / theirs[part]:5.1f}")
step_ours, step_theirs = sum(ours.values()), sum(theirs.values())
print(f"one step         micro {step_ours:6.3f} ms   torch {step_theirs:6.3f} ms"
      f"   ratio {step_ours / step_theirs:5.1f}")
