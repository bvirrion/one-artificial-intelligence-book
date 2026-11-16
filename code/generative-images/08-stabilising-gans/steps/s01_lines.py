import math

import torch
from torch import nn
from torch.nn.functional import logsigmoid


def mlp(dim_in=2, width=64, seed=0, act=nn.ReLU):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(dim_in, width), act(), nn.Linear(width, width), act(),
                         nn.Linear(width, 1))


def line(theta, n, g):
    """n points (theta, U[0, 1]); theta = 0 is the data, a vertical segment."""
    return torch.stack([theta + torch.zeros(n), torch.rand(n, generator=g)], 1)


def game(theta, steps=1000, n=256, seed=0):
    """A discriminator trained against the line at theta: its JS estimate, and the gradient of
    each generator loss with respect to theta."""
    D, g = mlp(seed=seed), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(D.parameters(), lr=1e-3)
    for _ in range(steps):
        real, fake = line(0.0, n, g), line(theta, n, g)
        loss = -logsigmoid(D(real)).mean() - logsigmoid(-D(fake)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    t = torch.tensor(theta, requires_grad=True)
    fake, real = line(t, 4096, g), line(0.0, 4096, g)
    value = logsigmoid(D(real)).mean() + logsigmoid(-D(fake)).mean()
    minimax = torch.autograd.grad(logsigmoid(-D(fake)).mean(), t, retain_graph=True)[0]
    nonsat = torch.autograd.grad(-logsigmoid(D(fake)).mean(), t)[0]
    return (value.item() + math.log(4)) / 2, minimax.item(), nonsat.item()


if __name__ == "__main__":
    print("theta   W (exact)  JS (exact)  JS (trained D)  d/dtheta: minimax  non-saturating")
    for theta in (1.0, 0.3, 0.1, 0.03):
        js, mm, ns = game(theta)
        print(f"{theta:5.2f} {theta:10.2f} {math.log(2):11.4f} {js:15.4f} {mm:18.6f}"
              f" {ns:15.4f}")
