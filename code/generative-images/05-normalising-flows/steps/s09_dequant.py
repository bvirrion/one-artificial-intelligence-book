import math

import torch
from lab.images import load_digits
from s06_stack import Flow

LEVELS = 17  # the digits' pixels are integers 0..16


def digit_vectors():
    tx, _, vx, _ = load_digits()
    return (tx * 16).round().flatten(1), (vx * 16).round().flatten(1)


def bits_per_dim(log_lik, dims=64):
    """A density on (x + u) / 17 bounds the probability of integers x: subtract 64 ln 17."""
    return -(log_lik - dims * math.log(LEVELS)) / (dims * math.log(2))


def train_on_digits(flow, dequantise, steps=1500, seed=0):
    x, v = digit_vectors()
    g, opt = torch.Generator().manual_seed(seed), torch.optim.Adam(flow.parameters(), lr=1e-3)
    g1 = torch.Generator().manual_seed(1)
    noise = torch.rand(v.shape, generator=g1) if dequantise else 0
    for step in range(1, steps + 1):
        xb = x[torch.randint(len(x), (128,), generator=g)]
        if dequantise:
            xb = xb + torch.rand(xb.shape, generator=g)
        loss = -flow.log_prob(xb / LEVELS).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                test = flow.log_prob((v + noise) / LEVELS).mean()
            print(f"  step {step:4d}: training log-likelihood {-loss.item():8.1f},"
                  f" test {test:8.1f} nats per digit")
    return flow


if __name__ == "__main__":
    for name, bound, dequantise in (("raw integers, unbounded log-scale", None, False),
                                    ("raw integers, log-scale within +-2", 2.0, False),
                                    ("dequantised, log-scale within +-2", 2.0, True)):
        print(name)
        flow = train_on_digits(Flow(dim=64, hidden=64, bound=bound), dequantise)
    with torch.no_grad():
        x, v = digit_vectors()
        u = torch.rand(v.shape, generator=torch.Generator().manual_seed(1))
        print(f"dequantised flow: {bits_per_dim(flow.log_prob((v + u) / LEVELS).mean()):.3f}"
              f" bits per pixel on test digits")
