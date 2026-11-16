import time

import torch
from s02_explicit import errors, score_net, train
from s03_implicit import implicit


def sliced(net, x, g):
    """Sliced score matching: the trace replaced by v . grad_x (v . s) for a random v, one
    backward pass whatever the dimension."""
    x = x.requires_grad_(True)
    s = net(x)
    v = torch.randn(x.shape, generator=g)
    hv = torch.autograd.grad((s * v).sum(), x, create_graph=True)[0]
    return ((hv * v).sum(1) + 0.5 * (s ** 2).sum(1)).mean()


def ms_per_loss(loss, d, repeats=20):
    net, g = score_net(extra=d - 2), torch.Generator().manual_seed(0)
    net[-1] = torch.nn.Linear(128, d)  # a score in d dimensions
    x = torch.randn(256, d, generator=g)
    start = time.perf_counter()
    for _ in range(repeats):
        loss(net, x.clone(), g).backward()
    return 1000 * (time.perf_counter() - start) / repeats


if __name__ == "__main__":
    e = errors(train(sliced))
    print("median relative error by distance to the nearest centre:"
          f" < 0.3: {e[0]:.3f}; 0.3 to 1: {e[1]:.3f}; > 1: {e[2]:.3f}")
    print("ms per loss and backward, batch 256:   d=2    d=8   d=32  d=128")
    for name, loss in (("exact trace", implicit), ("sliced", sliced)):
        times = [ms_per_loss(loss, d) for d in (2, 8, 32, 128)]
        print(f"{name:35s}" + "".join(f"{t:7.1f}" for t in times))
