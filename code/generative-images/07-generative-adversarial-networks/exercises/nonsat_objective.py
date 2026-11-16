"""Exercise 7: with D = D*, the non-saturating loss is KL(q || p) - 2 JS(p, q) plus terms that
do not depend on the generator. Both sides, numerically, for the densities of s03."""
import math

import _path  # noqa: F401
import torch
from s02_optimal import normal_pdf
from s03_js import integrate, kl, p

for shift in (-1.0, 0.0, 1.0, 1.5):
    def q(x, shift=shift):
        return normal_pdf(x, shift, 1.0)

    def d_star(x, q=q):
        return p(x) / (p(x) + q(x))

    def m(x, q=q):
        return 0.5 * (p(x) + q(x))

    left = integrate(lambda x: -q(x) * torch.log(d_star(x)))
    js = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    rest = integrate(lambda x: p(x) * torch.log(d_star(x)))
    right = kl(q, p) - 2 * js + math.log(4) + rest
    print(f"q = N({shift:4.1f}, 1): E_q[-log D*] {left:.4f};  KL(q||p) - 2 JS + log 4 + E_p log D*"
          f" {right:.4f};  KL(q||p) {kl(q, p):.4f}, JS {js:.4f}")
