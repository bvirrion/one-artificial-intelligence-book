import math

import torch
from s01_1d import MEAN, STD, real
from s02_optimal import frozen_fake, normal_pdf, optimum, train_discriminator
from torch.nn.functional import logsigmoid


def integrate(f, lo=-12.0, hi=12.0, n=200001):
    x = torch.linspace(lo, hi, n, dtype=torch.float64)
    return float(torch.trapezoid(f(x), x))


def p(x):
    return normal_pdf(x, MEAN, STD)


def q(x):
    return normal_pdf(x, -1.0, 1.0)


def kl(a, b):
    return integrate(lambda x: a(x) * (torch.log(a(x) + 1e-300) - torch.log(b(x) + 1e-300)))


if __name__ == "__main__":
    def m(x):
        return 0.5 * (p(x) + q(x))

    js = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    def v(x):
        return p(x) * torch.log(optimum(x)) + q(x) * torch.log(1 - optimum(x))

    value = integrate(v)
    print(f"V(D*, G) = {value:.4f};  2 JS(p, q) - log 4 = {2 * js - math.log(4):.4f}"
          f"  (JS = {js:.4f})")
    D, g = train_discriminator(frozen_fake), torch.Generator().manual_seed(7)
    with torch.no_grad():
        x, fake = real(100000, g), frozen_fake(100000, g)
        estimate = logsigmoid(D(x)).mean() + logsigmoid(-D(fake)).mean()
    print(f"the trained discriminator's estimate from samples: {estimate:.4f}")
    print(f"bounds: -log 4 = {-math.log(4):.4f} when p = q, 0 when they do not overlap")
