import types
from pathlib import Path

import lab.micro
import numpy as np
import torch
from torch.nn import functional as F

SOURCE = Path(lab.micro.__file__).read_text(encoding="utf8")
RESET = "def zero_grad(self):\n        for p in self.parameters:\n            p.grad = np.zeros_like(p.data)"
MUTANTS = {
    "sign of the matmul vjp": ("(g @ b.T, a.T @ g)", "(-g @ b.T, a.T @ g)"),
    "relu passes at zero": ("mask = self.data > 0", "mask = self.data >= 0"),
    "unbroadcast averages": ("g = g.sum(axis=axis, keepdims=True)", "g = g.mean(axis=axis, keepdims=True)"),
    "no shift in log_softmax": ("logits - Tensor(logits.data.max(axis=1, keepdims=True))", "logits"),
    "children not walked": ('yield from child._walk(prefix + name + ".")', "pass"),
    "shared parameter twice": ("if id(p) not in seen:", "if True:"),
    "optimiser never resets": (RESET, "def zero_grad(self):\n        pass"),
    "state_dict aliases": ("p.data.copy() for name, p", "p.data for name, p"),
}


def build(old=None, new=None):
    m = types.ModuleType("micro")
    exec(SOURCE if old is None else SOURCE.replace(old, new), m.__dict__)
    return m


def twin(m, sizes, seed=0):
    m.manual_seed(seed)
    layers, net = [], []
    for a, b in zip(sizes, sizes[1:], strict=False):
        layers += [m.Linear(a, b), m.ReLU()]
        net += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    ours, theirs = m.Sequential(*layers[:-1]), torch.nn.Sequential(*net[:-1]).double()
    theirs.load_state_dict({k: torch.tensor(v) for k, v in ours.state_dict().items()})
    return ours, theirs


def gradient_gap(m, ours, theirs, x, y):
    ours.zero_grad()
    m.cross_entropy(ours(m.Tensor(x)), y).backward()
    theirs.zero_grad()
    F.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y)).backward()
    mine = dict(ours.named_parameters())
    return max(np.abs(mine[k].grad - p.grad.numpy()).max() for k, p in theirs.named_parameters())


def point(seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(16, 8)), rng.integers(0, 3, 16)


def one_point(m):
    return gradient_gap(m, *twin(m, (8, 6, 3)), *point(0)) < 1e-10


def ten_points(m):
    return all(gradient_gap(m, *twin(m, (8, 6, 3), s), *point(s)) < 1e-10 for s in range(10))


def lockstep(m):
    ours, theirs = twin(m, (8, 6, 3))
    x, y = point(0)
    opt, sgd = m.SGD(ours.parameters(), lr=0.5), torch.optim.SGD(theirs.parameters(), lr=0.5)
    for _ in range(20):
        opt.zero_grad()
        m.cross_entropy(ours(m.Tensor(x)), y).backward()
        opt.step()
        sgd.zero_grad()
        F.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y)).backward()
        sgd.step()
    return np.abs(ours[0].weight.data - theirs[0].weight.detach().numpy()).max() < 1e-9


def count(m):
    return m.Sequential(m.Linear(8, 6), m.ReLU(), m.Linear(6, 3)).num_parameters() == 8 * 6 + 6 + 6 * 3 + 3


def large(m):
    x, y = point(0)
    with np.errstate(all="ignore"):
        return gradient_gap(m, *twin(m, (8, 3)), 1e4 * x, y) < 1e-6


def at_zero(m):
    ours, theirs = twin(m, (8, 6, 3))
    state = {k: 0 * v if k.endswith("bias") else v for k, v in ours.state_dict().items()}
    ours.load_state_dict(state)
    theirs.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
    return gradient_gap(m, ours, theirs, np.zeros((4, 8)), np.array([0, 1, 2, 0])) < 1e-10


def broadcast(m):
    a0, b0 = np.array([[2.0, 3.0, 4.0]]), np.random.default_rng(0).normal(size=(5, 3))
    a, ta = m.Tensor(a0), torch.tensor(a0, requires_grad=True)
    (a * m.Tensor(b0)).sum().backward()
    (ta * torch.tensor(b0)).sum().backward()
    return np.abs(a.grad - ta.grad.numpy()).max() < 1e-10


def shared(m):
    a, b = m.Linear(3, 3), m.Linear(3, 3)
    b.weight = a.weight
    return len(m.Sequential(a, b).parameters()) == 3


def snapshot(m):
    model = m.Linear(3, 3)
    saved = model.state_dict()
    model.weight.grad = np.ones((3, 3))
    m.SGD(model.parameters(), lr=0.1).step()
    return not np.array_equal(saved["weight"], model.weight.data)


TESTS = (one_point, ten_points, lockstep, count, large, at_zero, broadcast, shared, snapshot)


def fires(m, test):
    try:
        return not test(m)
    except Exception:
        return True


def row(name, m):
    print(f"{name:24s}" + "".join(f"{'x' if fires(m, t) else '.':>6s}" for t in TESTS))


if __name__ == "__main__":
    print(f"{'':24s}" + "".join(f"{t.__name__[:5]:>6s}" for t in TESTS))
    row("the framework as written", build())
    for name, (old, new) in MUTANTS.items():
        assert old in SOURCE, name
        row(name, build(old, new))
